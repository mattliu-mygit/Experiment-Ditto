"""Independently rescore the panel with the upstream C tokenizer and sequential KV runtime."""
import argparse
import json
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from agentlab.story_model import Tokenizer
from agentlab.story_probe import digest
from agentlab.cli import destination, write_json

RUNTIME_SHA = "9c4f2d5c6ae01b71726d1cc37530d71e60bff0ec7cc012565f16a43c1ca658bd"
SIGNATURE = "void matmul(float* xout, float* x, float* w, int n, int d) {"
QUANTIZER = """
    float rounded[n], maxabs = 1e-8f;
    for (int j = 0; j < n; ++j) maxabs = fmaxf(maxabs, fabsf(x[j]));
    float scale = maxabs / 127.0f;
    for (int j = 0; j < n; ++j) rounded[j] = nearbyintf(x[j] / scale) * scale;
    x = rounded;
"""


def write_checkpoint(weights, path):
    with np.load(weights, allow_pickle=False) as archive, path.open("wb") as target:
        # Legacy llama2.c layout, untied classifier, folded RMS gains, unused RoPE slots.
        target.write(struct.pack("<7i", 64, 172, 5, 8, 4, -512, 256))
        parts = [archive["emb"], np.ones((5, 64))]
        for block in (("wq", "wk", "wv", "wo"), ("w1", "w2", "w3"), ("cls",)):
            for key in block:
                parts.append(archive["q_" + key] * archive["s_" + key][..., None])
            if block[0] == "wq":
                parts.append(np.ones((5, 64)))
            if block[0] == "w1":
                parts.extend([np.ones(64), np.zeros(256 * 8)])
        for part in parts:
            target.write(part.astype("<f4").tobytes())


def verify(assets, study, out):
    source = assets / "run.c"
    protocol = json.loads((study / "protocol.json").read_text())
    for name, record in protocol["artifacts"].items():
        if digest(assets / name) != record["sha256"]:
            raise ValueError(f"wrong data for {name}")
    if digest(source) != RUNTIME_SHA:
        raise ValueError("expected pinned llama2.c run.c")
    rows = [json.loads(line) for line in (study / "predictions.jsonl").read_text().splitlines()]
    colors = protocol["colors"]
    queries = "".join(row["prompt"] + "\t" + protocol["answer"].format(color=color) + "\n"
                      for row in rows for color in colors)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        runtime = source.read_text().replace(SIGNATURE, SIGNATURE + QUANTIZER)
        driver = Path(__file__).with_suffix(".c").read_text()
        (folder / "verify.c").write_text("#define TESTING\n" + runtime + "\n" + driver)
        subprocess.run(["cc", "-O2", "verify.c", "-lm", "-o", "verify"], cwd=folder, check=True)
        write_checkpoint(assets / "qat_int4.npz", folder / "checkpoint")
        scores = subprocess.run([str(folder / "verify"), str(folder / "checkpoint"),
                                 str((assets / "tok512.bin").resolve())], input=queries, text=True,
                                stdout=subprocess.PIPE, check=True).stdout.splitlines()
    expected = np.array([[r["answer_logp"][color] for color in colors] for r in rows])
    tokenizer = Tokenizer(assets / "tok512.bin")
    prompts = (row["prompt"] + protocol["answer"].format(color=color) for row in rows for color in colors)
    values = []
    for text, line in zip(prompts, scores, strict=True):
        value, *token_ids = line.split()
        if list(map(int, token_ids)) != tokenizer.encode(text):
            raise ValueError("independent tokenization disagrees")
        values.append(float(value))
    actual = np.array(values, dtype=float).reshape(expected.shape)
    if not np.isfinite(actual).all():
        raise ValueError("nonfinite reference score")
    agreement = int((expected.argmax(axis=1) == actual.argmax(axis=1)).sum())
    delta = np.abs(actual - expected)
    reference_counts = {arm: 0 for arm in protocol["arms"]}
    changes = []
    for row, scores in zip(rows, actual):
        winner = colors[int(scores.argmax())]
        reference_counts[row["arm"]] += int(winner == row["gold"])
        if winner != row["prediction"]:
            changes.append({"world": row["world"], "target": row["target"], "arm": row["arm"],
                            "numpy_choice": row["prediction"], "c_choice": winner, "gold": row["gold"],
                            "numpy_scores": row["answer_logp"], "c_scores": dict(zip(colors, scores))})
    with destination(out) as stage:
        write_json(stage / "reference.json", {"upstream_runtime_sha256": RUNTIME_SHA,
                   "candidate_scores_compared": int(expected.size), "decisions_compared": len(rows),
                   "identical_token_sequences": len(values), "identical_choices": agreement,
                   "c_correct_by_arm": reference_counts, "choice_disagreements": changes, "max_absolute_logp_difference": float(delta.max()),
                   "median_absolute_logp_difference": float(np.median(delta)),
                   "predictions_sha256": digest(study / "predictions.jsonl")})



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("assets", "study", "out"):
        parser.add_argument("--" + arg, required=True, type=Path)
    verify(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
