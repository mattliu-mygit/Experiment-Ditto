"""Run a fixed-model, paired evidence-selection experiment on a factorial panel."""
import argparse
import hashlib
import itertools
import json
import platform
import random
import time
from collections import Counter
from pathlib import Path

from .cli import destination, write_json

PROTOCOL = Path(__file__).resolve().parents[1] / "protocols" / "story-evidence.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def panel(spec):
    names = spec["names"]
    rng = random.Random(spec["order_seed"])
    for world, assignment in enumerate(itertools.permutations(spec["colors"])):
        records = dict(zip(names, assignment))
        order = rng.sample(names, len(names))
        for target in names:
            yield {"world": world, "target": target, "records": records, "order": order}


def prompt_for(spec, case, arm):
    target, order = case["target"], case["order"]
    if arm == "all_records":
        keys = order
    elif arm == "keyed_lookup":
        keys = [target]
    elif arm == "wrong_lookup":
        keys = [order[(order.index(target) + 1) % len(order)]]
    elif arm == "no_records":
        keys = []
    else:
        raise ValueError(f"unknown evidence policy {arm}")
    sentences = [spec["record"].format(name=key, color=case["records"][key]) for key in keys]
    return " ".join([*sentences, spec["query"].format(name=target)]), keys


def compare(rows, left, right):
    pairs = {}
    for row in rows:
        pairs.setdefault((row["world"], row["target"]), {})[row["arm"]] = row["correct"]
    wins = sum(values[left] and not values[right] for values in pairs.values())
    losses = sum(values[right] and not values[left] for values in pairs.values())
    return {"left": left, "right": right, "wins": wins, "losses": losses,
            "ties": len(pairs) - wins - losses, "paired_difference_pp": 100 * (wins - losses) / len(pairs)}


def run(assets, out):
    import numpy as np
    from .story_model import StoryReader

    config = json.loads(PROTOCOL.read_text())
    with destination(out) as stage:
        asset_hashes = {name: digest(assets / name) for name in config["artifacts"]}
        for name, value in asset_hashes.items():
            if value != config["artifacts"][name]["sha256"]:
                raise ValueError(f"wrong SHA-256 for {name}")
        write_json(stage / "protocol.json", config)
        cases = list(panel(config))
        write_json(stage / "cases.json", cases)
        colors = config["colors"]
        answers = [config["answer"].format(color=color) for color in colors]
        model = StoryReader(assets / "qat_int4.npz", assets / "tok512.bin")
        rows, counts = [], {arm: Counter() for arm in config["arms"]}
        start_wall, start_cpu = time.perf_counter(), time.process_time()
        for case in cases:
            gold = case["records"][case["target"]]
            for arm in config["arms"]:
                prompt, keys = prompt_for(config, case, arm)
                scores, positions = model.score(prompt, answers)
                prediction = colors[max(range(len(colors)), key=scores.__getitem__)]
                rows.append({"world": case["world"], "target": case["target"], "arm": arm,
                             "keys_read": keys, "prompt": prompt, "gold": gold,
                             "prediction": prediction, "answer_logp": dict(zip(colors, scores)),
                             "correct": prediction == gold, "positions": positions})
                counts[arm].update(cases=1, correct=int(prediction == gold),
                                   token_positions=positions, candidate_forward_passes=len(colors),
                                   keyed_lookups=int(arm in ("keyed_lookup", "wrong_lookup")),
                                   records_read=len(keys))
        wall, cpu = time.perf_counter() - start_wall, time.process_time() - start_cpu
        with (stage / "predictions.jsonl").open("w") as log:
            for row in rows:
                log.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        write_json(stage / "summary.json", {"arms": counts, "cases": len(cases),
                   "primary": compare(rows, *config["primary"]), "control": compare(rows, *config["control"])})
        write_json(stage / "receipt.json", {"python": platform.python_version(), "numpy": np.__version__,
                   "machine": platform.machine(), "protocol_sha256": digest(PROTOCOL),
                   "cases_sha256": digest(stage / "cases.json"), "assets_sha256": asset_hashes,
                   "prediction_sha256": digest(stage / "predictions.jsonl"),
                   "code_sha256": {name: digest(Path(__file__).with_name(name)) for name in
                                   ("story_model.py", "story_probe.py")},
                   "forward_passes": sum(item["candidate_forward_passes"] for item in counts.values()),
                   "wall_seconds_inference_loop": wall, "process_cpu_seconds_inference_loop": cpu,
                   "external_inference_calls": 0, "external_inference_usd": 0,
                   "local_infrastructure_usd": None})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.assets, args.out)


if __name__ == "__main__":
    main()
