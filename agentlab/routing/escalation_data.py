"""Rebuild the selected CLINC150 panels from verified upstream JSON files."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

from ..api import canonical
from ..cli import destination, write_json
from .panel import ROOT, normalized

PROTOCOL = ROOT / "protocols/conditional-escalation.json"
SOURCE = ROOT / "results/pass7/source"


def read_part(folder, name):
    path = folder / (name + ".json.gz")
    raw = gzip.decompress(path.read_bytes())
    manifest = json.loads((folder / "manifest.json").read_text())
    if hashlib.sha256(raw).hexdigest() != manifest["parts_sha256"][name]:
        raise ValueError(f"data mismatch for {name}")
    return json.loads(raw)


def prepare(raw, out):
    spec = json.loads(PROTOCOL.read_text())
    source = {}
    for name, checksum in spec["source_sha256"].items():
        content = (raw / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != checksum:
            raise ValueError(f"wrong source for {name}")
        source[name] = json.loads(content)
    labels = {label: domain for domain in spec["domains"] for label in source["domains.json"][domain]}
    seen, parts, dropped = set(), {}, {}
    for split in ("train", "val", "test"):
        cases, answers = [], {}
        discarded = 0
        for i, (text, label) in enumerate(source["data_full.json"][split]):
            if label not in labels:
                continue
            key = normalized(text)
            if key in seen:
                discarded += 1
                continue
            seen.add(key)
            row = dict(id=f"{split}-{i}", text=text, domain=labels[label])
            if split == "test":
                answers[row["id"]] = label
            else:
                row["label"] = label
            cases.append(row)
        parts[split] = cases
        dropped[split] = discarded
        if split == "test":
            parts["test_labels"] = answers
    with destination(out) as stage:
        digests = {}
        for name, obj in parts.items():
            raw_bytes = canonical(obj)
            digests[name] = hashlib.sha256(raw_bytes).hexdigest()
            (stage / (name + ".json.gz")).write_bytes(gzip.compress(raw_bytes, mtime=0))
        write_json(stage / "manifest.json", {"source": spec["source"], "source_sha256": spec["source_sha256"],
                   "parts_sha256": digests, "dropped_duplicate": dropped, "sizes": {k: len(v) for k,v in parts.items()}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.raw, args.out)
