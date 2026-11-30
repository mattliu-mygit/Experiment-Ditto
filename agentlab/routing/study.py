"""Run three workflows using an in-process, CPU-only local GGUF. No network client."""
import argparse
import hashlib
import json
import os
import platform
import random
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean

from ..api import seed_for
from .panel import PROTOCOL, bm25, fingerprint, make_panel

MODEL_SHA = "decd2598bc2c8ed08c19adc3c8fdd461ee19ed5708679d1c54ef54a5a30d4f33"


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class LocalGGUF:
    def __init__(self, path, threads):
        if not path.is_file():
            raise FileNotFoundError(f"local GGUF checkpoint is missing: {path}")
        if file_hash(path) != MODEL_SHA:
            raise ValueError("file is not the pinned SmolLM2-1.7B-Instruct Q4_K_M checkpoint")
        try:
            import llama_cpp
        except ImportError as error:
            raise RuntimeError("install llama-cpp-python to run local GGUF inference") from error
        self.model = llama_cpp.Llama(model_path=str(path), n_threads=threads, n_gpu_layers=0,
                                     n_ctx=4096, seed=17, verbose=False)
        if not self.model.metadata.get("tokenizer.chat_template"):
            raise ValueError("expected an embedded chat template in the pinned checkpoint")
        self.identity = {"engine": "llama-cpp-python", "version": llama_cpp.__version__,
                         "weights_sha256": MODEL_SHA, "threads": threads, "context": 4096,
                         "python": platform.python_version(), "machine": platform.machine()}

    def chat(self, messages, decoding):
        self.model.reset()
        result = self.model.create_chat_completion(messages=messages, **decoding)
        return result["choices"][0]["message"]["content"], result["usage"]


def instructions(system, data):
    return [{"role": "system", "content": system},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False)}]


def shortlist(text, cards, k):
    allowed = {c["id"] for c in cards}
    chosen = []
    for token in text.replace(",", " ").split():
        key = token.upper().strip("[]\"'")
        if key in allowed and key not in chosen:
            chosen.append(key)
        if len(chosen) == k:
            break
    return chosen


def store_json(path, obj, exclusive=False):
    """Publish a complete record. Immutable request receipts survive an interrupted run."""
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            json.dump(obj, out, sort_keys=True, indent=2, allow_nan=False)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        if exclusive:
            os.link(tmp, path)
        else:
            os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def measured_chat(path, backend, messages, decoding):
    signature = fingerprint([messages, decoding])
    if path.exists():
        previous = json.loads(path.read_text())
        if previous["request_sha256"] != signature:
            raise ValueError("stored request differs from the current workflow")
        return previous
    start_wall, start_cpu = time.perf_counter(), time.process_time()
    text, usage = backend.chat(messages, decoding)
    wall, cpu = time.perf_counter() - start_wall, time.process_time() - start_cpu
    if not isinstance(text, str):
        raise ValueError("invalid model content")
    record = {"request_sha256": signature, "messages": messages, "text": text,
              "wall_seconds": wall, "cpu_seconds": cpu}
    for key in ("prompt_tokens", "completion_tokens"):
        count = usage[key]
        if type(count) is not int or count < 0:
            raise ValueError("backend omitted valid token usage")
        record[key] = count
    store_json(path, record, exclusive=True)
    return record


def episode(case, arm, spec, backend, folder):
    cards = case["cards"]
    calls = []
    retrieval_seconds = 0.0
    if arm == "all_records":
        evidence = cards
    elif arm == "bm25":
        start = time.perf_counter()
        keys = bm25(case)[:spec["top_k"]]
        index = {c["id"]: c for c in cards}
        evidence = [index[k] for k in keys]
        retrieval_seconds = time.perf_counter() - start
    elif arm == "model_chosen":
        catalog = [{k: c[k] for k in ("id", "title", "examples")} for c in cards]
        msg = instructions(spec["selector_system"], {"question": case["question"], "catalog": catalog})
        call = measured_chat(folder / "select.json", backend, msg, spec["decoding"])
        calls.append(call)
        keys = shortlist(call["text"], cards, spec["top_k"])
        index = {c["id"]: c for c in cards}
        evidence = [index[k] for k in keys]
    else:
        raise ValueError(f"unknown policy {arm}")
    msg = instructions(spec["reader_system"], {"question": case["question"], "cards": evidence})
    call = measured_chat(folder / "answer.json", backend, msg, spec["decoding"])
    calls.append(call)
    response = call["text"].strip().upper()
    visible_codes = {c["code"] for c in evidence}
    return {"id": case["id"], "category": case["category"], "arm": arm, "evidence": [c["id"] for c in evidence],
            "gold_visible": case["gold_code"] in visible_codes, "correct": response in visible_codes and response == case["gold_code"],
            "format_valid": response in visible_codes or response == "UNKNOWN", "answer": response,
            "model_calls": len(calls), "records_read": len(evidence), "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
            "completion_tokens": sum(c["completion_tokens"] for c in calls),
            "model_wall_seconds": sum(c["wall_seconds"] for c in calls),
            "model_cpu_seconds": sum(c["cpu_seconds"] for c in calls), "lexical_retrieval_seconds": retrieval_seconds}


def comparison(rows, left, right, seed, draws=4000):
    lookup = {(r["id"], r["arm"]): r for r in rows}
    groups = defaultdict(list)
    for r in rows:
        if r["arm"] == left:
            groups[r["category"]].append(int(r["correct"]) - int(lookup[r["id"], right]["correct"]))
    values = [d for group in groups.values() for d in group]
    rng = random.Random(seed)
    boot = sorted(mean(v for g in groups.values() for v in rng.choices(g, k=len(g))) for _ in range(draws))
    return {"left": left, "right": right, "wins": values.count(1), "losses": values.count(-1),
            "ties": values.count(0), "difference_pp": 100 * mean(values),
            "stratified_bootstrap_95_pp": [100 * boot[draws // 40], 100 * boot[-1 - draws // 40]]}


def run(backend, out, spec, panel):
    import fcntl
    out.mkdir(parents=True, exist_ok=True)
    identity = {"backend": backend.identity, "spec_sha256": fingerprint(spec), "panel_sha256": fingerprint(panel),
                "runner_sha256": file_hash(Path(__file__)), "generator_sha256": file_hash(PROTOCOL.parent.parent / "agentlab/routing/panel.py")}
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = out / "manifest.json"
        if manifest.exists() and json.loads(manifest.read_text()) != identity:
            raise ValueError("run identity changed; choose a new output directory")
        if not manifest.exists():
            if any(p.name != "run.lock" for p in out.iterdir()):
                raise ValueError("expected an empty output directory")
            store_json(manifest, identity, exclusive=True)
        rows = []
        for case in panel:
            arms = sorted(spec["arms"], key=lambda a: seed_for(spec["seed"], case["id"], a))
            for arm in arms:
                folder = out / case["id"] / arm
                folder.mkdir(parents=True, exist_ok=True)
                row_path = folder / "outcome.json"
                if not row_path.exists():
                    store_json(row_path, episode(case, arm, spec, backend, folder), exclusive=True)
                rows.append(json.loads(row_path.read_text()))
        fields = ["correct", "gold_visible", "format_valid", "model_calls", "records_read", "prompt_tokens",
                  "completion_tokens", "model_wall_seconds", "model_cpu_seconds", "lexical_retrieval_seconds"]
        totals = {a: {key: sum(r[key] for r in rows if r["arm"] == a) for key in fields} for a in spec["arms"]}
        summary = {"cases": len(panel), "totals": totals, "external_inference_usd": 0, "local_infrastructure_usd": None}
        for key in ("primary", "secondary"):
            summary[key] = comparison(rows, *spec[key], seed=spec["seed"])
        store_json(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    spec, _, _, panel = make_panel()
    try:
        backend = LocalGGUF(args.gguf, args.threads)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        parser.exit(2, f"{error}\n")
    run(backend, args.out, spec, panel)
