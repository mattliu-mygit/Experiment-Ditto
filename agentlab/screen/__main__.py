"""Run or reproduce the second-pass experiments."""
from pathlib import Path
import argparse
import json
from ..cli import destination
from .study import execute


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind",choices=["sim","digits","ocr"])
    p.add_argument("--out",required=True)
    p.add_argument("--protocol",default="protocols/screen-v2.json")
    p.add_argument("--replay",type=Path,help="use a completed local panel study directory")
    a = p.parse_args()
    if a.kind=="sim" and a.replay:
        p.error("sim outcomes are regenerated directly from seeds")
    spec = json.loads(Path(a.protocol).read_text())
    if a.replay and json.loads((a.replay/"protocol.json").read_text())!=spec:
        p.error("replay protocol differs from source")
    with destination(a.out) as folder:
        execute(folder,a.kind,spec,a.replay)
    print(f"Completed {a.kind} study in {a.out}")


if __name__=="__main__":
    main()
