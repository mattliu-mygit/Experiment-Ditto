"""Collect a paired local-only two-hop tool-agent panel for trace selection."""
import argparse
import json
import time
from pathlib import Path

from .routing.study import LocalGGUF, measured_chat, store_json
from .trace_archive import count_trace, digest, question_features

SYSTEM = ('Return one JSON object per turn. To open a record return {"tool":"open","id":"..."}; '
          'to submit a code return {"tool":"answer","code":"..."}. Open the request record, '
          'then its indicated bin, then submit its delivery code. You have four turns.')
DECODING = {"temperature": 0, "max_tokens": 64}
TEMPLATES = ("What delivery code belongs to request {}?", "Which code should be used for request {}?",
             "Find the delivery code for request {}.", "Use the parcel directory to resolve request {}.")


def case_at(index):
    def tag(field):
        return digest(f"ditto-parcel-v1/{index}/{field}")[:10].upper()
    key, bin_id, code = "REQ-"+tag("request"), "BIN-"+tag("bin"), "D-"+tag("code")
    question = TEMPLATES[index % len(TEMPLATES)].format(key)
    return dict(id=digest(question), question=question, key=key, bin=bin_id, code=code)


def attempt(case, ask, retry_hint=""):
    prompt = case["question"] + ("\n"+retry_hint if retry_hint else "")
    history = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    events, actions, observations = [], [], []
    opened_request = opened_bin = success = False
    tool_seconds = 0.0
    for _ in range(4):
        reply = ask(history)
        start = time.perf_counter()
        try:
            op = json.loads(reply)
        except (TypeError, ValueError):
            op = None
        if not isinstance(op, dict):
            op = {}
        tool = op.get("tool")
        if tool == "answer":
            success = opened_bin and op.get("code") == case["code"]
            action, obs = "Finish["+str(op.get("code"))+"]", "Submitted."
        elif tool == "open" and op.get("id") == case["key"]:
            opened_request = True
            action, obs = "Search["+case["key"]+"]", "The destination bin is "+case["bin"]+"."
        elif tool == "open" and opened_request and op.get("id") == case["bin"]:
            opened_bin = True
            action, obs = "Lookup["+case["bin"]+"]", "The delivery code is "+case["code"]+"."
        else:
            action, obs = "Invalid["+str(op.get("id", tool))+"]", "Could not find a valid open record or answer."
        tool_seconds += time.perf_counter() - start
        actions.append(action)
        observations.append(obs)
        events.append({"action": action, "observation": obs})
        if tool == "answer":
            break
        history = [*history, {"role": "assistant", "content": reply}, {"role": "user", "content": obs}]
    return dict(success=int(success), trace=count_trace(actions, observations), events=events,
                model_calls=len(actions), environment_steps=len(observations), tool_seconds=tool_seconds)


def collect(backend, directory):
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {"model": backend.identity, "system": SYSTEM, "decoding": DECODING,
                "schema": 1, "panel": [case_at(i)["id"] for i in range(100)]}
    manifest_path = directory/"manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("resumption requires identical model and panel")
    else:
        store_json(manifest_path, manifest, exclusive=True)
    panel = []
    for index in range(100):
        case = case_at(index)
        home = directory/case["id"]
        home.mkdir(exist_ok=True)
        done = home/"case.json"
        if done.exists():
            panel.append(json.loads(done.read_text()))
            continue
        def run(name, hint=""):
            calls = []
            def ask(messages):
                receipt = measured_chat(home/f"{name}-{len(calls)}.json", backend, messages, DECODING)
                calls.append(receipt)
                return receipt["text"]
            episode = attempt(case, ask, hint)
            for field in ("prompt_tokens", "completion_tokens", "wall_seconds", "cpu_seconds"):
                episode[field] = sum(c[field] for c in calls)
            return episode
        first = run("first")
        episodes = {"first": first}
        plain = reflection = first["success"]
        if not first["success"]:
            # Common first attempt. Both retries start from reset state and get one new attempt.
            retry = "The previous attempt failed. Start a new attempt."
            hints = retry + "\nPrevious external actions and tool responses:\n" + json.dumps(first["events"])
            episodes["plain_retry"] = run("plain_retry", retry)
            episodes["guided_retry"] = run("guided_retry", hints)
            plain, reflection = episodes["plain_retry"]["success"], episodes["guided_retry"]["success"]
        record = dict(id=case["id"], question=question_features(case["question"]), first=first["success"],
                      trace=first["trace"], plain=plain, reflection=reflection, episodes=episodes)
        store_json(done, record, exclusive=True)
        panel.append(record)
    return panel


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    rows = collect(LocalGGUF(args.model, args.threads), args.out)
    # Per-case receipts are the resumable source of truth for both consolidated files.
    store_json(args.out/"totals.json", {
        "evidence": "fresh local instruction-model inference", "provider_billing_usd": 0,
        **{field:sum(e[field] for r in rows for e in r["episodes"].values())
           for field in ("model_calls", "environment_steps", "prompt_tokens", "completion_tokens",
                         "cpu_seconds", "wall_seconds", "tool_seconds")}})
    tmp = args.out/"cases.jsonl.tmp"
    tmp.write_text("".join(json.dumps({k:v for k,v in r.items() if k != "episodes"})+"\n" for r in rows))
    tmp.replace(args.out/"cases.jsonl")
