"""Reduce pinned public ReAct logs to external tool counts and joint outcomes."""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

COMMIT = "218cf0ef1df84b05ce379dd4a8e47f17766733a0"
DIGESTS = ("a0c5a57931e35f848bc3a71f6d0e0c6c93c9fe56ec0c8c79e3bd798dd95e7efe",
           "f6bb70df2c52188baedf213ddf76f9b0d505a285102ed97e68568e2596b7a3e1")


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def question_features(question):
    words = question.lower().split()
    return [len(words), *(int(words[0] == w) for w in ("who", "what", "which"))]


def count_trace(actions, observations):
    commands = Counter(a.split("[", 1)[0].strip().lower() for a in actions)
    misses = sum(o.lower().startswith("could not find") for o in observations)
    return [len(actions), commands["search"], commands["lookup"], commands["finish"],
            len(actions) - len(set(actions)), len(observations), misses]


def parse(log):
    trials = {}
    for number, body in re.findall(r"^BEGIN TRIAL (\d+)\s*\n(.*?)(?=^BEGIN TRIAL |\Z)", log, re.M | re.S):
        if int(number) > 2:
            continue
        summary = re.search(r"^Trial summary: Correct: (\d+), Incorrect: (\d+), Halted: (\d+)", body, re.M)
        if not summary:
            raise ValueError("missing upstream trial totals")
        sections = re.split(r"^-+ BEGIN (CORRECT|INCORRECT|HALTED) AGENTS -+\s*$", body, flags=re.M)
        collection = {}
        counts = Counter()
        for status, group in zip(sections[1::2], sections[2::2]):
            for question, lines in re.findall(r"^Question:[ \t]*(.+?)\n(.*?)(?=^Question:|\Z)", group, re.M | re.S):
                question = question.split("You have attempted to answer", 1)[0].strip()
                ident = digest(question)
                actions = re.findall(r"^Action \d+: (.*)$", lines, re.M)
                obs = re.findall(r"^Observation \d+: (.*)$", lines, re.M)
                record = (int(status == "CORRECT"), question_features(question), count_trace(actions, obs))
                if ident in collection and collection[ident] != record:
                    raise ValueError("conflicting duplicate question")
                collection[ident] = record
                counts[status] += 1
        if counts["CORRECT"] != int(summary[1]):
            raise ValueError("extracted case counts disagree with the archive")
        trials[int(number)] = collection
    if trials.keys() != {1, 2} or not trials[2].keys() <= trials[1].keys():
        raise ValueError("unaligned trial panels")
    if any(row[0] > trials[2].get(i, (0,))[0] for i, row in trials[1].items()):
        raise ValueError("archive did not carry successes forward")
    return trials


def extract(paths):
    logs = []
    for path, expected in zip(paths, DIGESTS):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"upstream file digest mismatch: {path}")
        logs.append(parse(data.decode()))
    base, reflect = logs
    if base[1].keys() != reflect[1].keys() or len(base[1]) != 100:
        raise ValueError("expected two aligned 100-question panels")
    return [dict(id=i, question=base[1][i][1], first=base[1][i][0], trace=base[1][i][2],
                 plain=base[2][i][0], reflection=reflect[2].get(i, (0,))[0],
                 reflection_status_present=i in reflect[2], reflection_first=reflect[1][i][0])
            for i in sorted(base[1])]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("reflection", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in extract([args.base, args.reflection])))
