"""Run a small, fresh local OCR batch and write a timing and prediction receipt."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from time import perf_counter

from .cli import destination,write_json
from .screen.ocr import OCR


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--offset",type=int,default=20000)
    p.add_argument("--count",type=int,default=12)
    a=p.parse_args()
    if a.offset<0 or a.count<1:
        p.error("invalid case range")
    spec=json.loads((Path(__file__).resolve().parent.parent/"protocols/screen-v2.json").read_text())
    with destination(a.out) as out:
        started=datetime.now(timezone.utc).isoformat()
        wall=perf_counter()
        cpu=os.times()
        workload=OCR(spec)
        cases=workload.panel("hidden",offset=a.offset,count=a.count)
        after=os.times()
        usage=dict(kind="fresh Tesseract execution on generated documents",started_utc=started,
                   ended_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=perf_counter()-wall,
                   child_user_seconds=after.children_user-cpu.children_user,
                   child_system_seconds=after.children_system-cpu.children_system,
                   cases=len(cases),case_offset=a.offset,provider_api_calls=0,**workload.meta)
        write_json(out/"receipt.json",usage)
        write_json(out/"predictions.json",[dict(uid=c.uid,family=c.family,truth=c.truth,
                    variants={k:v.prediction for k,v in c.cells.items()}) for c in cases])
        print(f"{usage['calls']} fresh OCR subprocess invocations on {len(cases)} documents in "
              f"{usage['elapsed_seconds']:.2f} seconds")


if __name__=="__main__":
    main()
