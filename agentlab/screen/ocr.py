"""Rendered inventory documents read by the installed Tesseract English model."""
from __future__ import annotations

import csv
import hashlib
import io
import os
from pathlib import Path
import random
import shutil
import subprocess
from time import perf_counter

from .policy import Case, Cell
from ..api import seed_for

FONT_ROOT = Path("/usr/share/fonts/truetype")
FONTS = {"dev": ("dejavu/DejaVuSans.ttf","liberation/LiberationSerif-Regular.ttf",
                 "dejavu/DejaVuSansMono.ttf"),
         "hidden": ("open-sans/OpenSans-Regular.ttf","liberation/LiberationMono-Regular.ttf")}


def normalized(s):
    return " ".join(s.casefold().split())


class OCR:
    def __init__(self, spec):
        import PIL
        self.n = {"dev":spec["ocr_dev"], "hidden":spec["ocr_hidden"]}
        self.cutoff = spec["ocr"]["retry_confidence"]
        self.root = Path(os.environ.get("AGENTLAB_FONT_ROOT",FONT_ROOT))
        self.exe = shutil.which("tesseract")
        if self.exe is None:
            raise RuntimeError("Tesseract executable required for fresh OCR measurement")
        version = subprocess.check_output([self.exe,"--version"],text=True).splitlines()[0]
        fonts = {f:hashlib.sha256((self.root/f).read_bytes()).hexdigest()
                 for files in FONTS.values() for f in files}
        info = subprocess.check_output([self.exe,"--list-langs"],text=True)
        if "eng" not in info.splitlines():
            raise RuntimeError("English Tesseract model unavailable")
        model_dir = info.split('"')[1] if '"' in info else os.environ.get("TESSDATA_PREFIX","")
        weights = Path(model_dir)/"eng.traineddata"
        self.meta = dict(engine=version,pillow=PIL.__version__,fonts=fonts,
                         english_sha256=hashlib.sha256(weights.read_bytes()).hexdigest() if weights.is_file() else None,
                         units="unique OCR invocations per case",calls=0,ocr_wall_seconds=0.)

    def render(self, split, i):
        from PIL import Image, ImageDraw, ImageFont, ImageFilter
        rng = random.Random(seed_for("document-v2",split,i))
        fontfile = FONTS[split][i%len(FONTS[split])]
        size = rng.choice([11,13,16,20,24])
        font = ImageFont.truetype(str(self.root/fontfile),size)
        batch = "".join(rng.choices("BCDEFGHJKLMNPQRSTUVWXYZ0123456789",k=5))
        number = rng.randrange(100,9999)
        parts = rng.choice([("LOT",batch),("PO",f"{number}-{batch}"),("Total",f"{number//100}.{number%100:02}"),
                            ("ITEM",f"{batch} {number}")])
        multi = rng.random() < .30
        content = ("\n" if multi else " ").join(parts)
        box = ImageDraw.Draw(Image.new("L",(1,1))).multiline_textbbox((0,0),content,font=font,spacing=1)
        background = rng.randint(185,255)
        image = Image.new("L",(box[2]-box[0]+20,box[3]-box[1]+18),background)
        ImageDraw.Draw(image).multiline_text((10-box[0],8-box[1]),content,font=font,
                                             fill=rng.randint(10,100),spacing=1)
        image = image.rotate(rng.choice([-4,-2,0,0,2,4]),resample=Image.Resampling.BICUBIC,
                             expand=True,fillcolor=background)
        image = image.filter(ImageFilter.GaussianBlur(rng.choice([0,.25,.45,.65])))
        return image, normalized(" ".join(parts)), fontfile

    def recognize(self, image, mode):
        from PIL import Image,ImageOps
        if mode in ("enlarge-line","contrast-block"):
            image = image.resize((image.width*3,image.height*3),Image.Resampling.LANCZOS)
        if mode == "contrast-block":
            image = ImageOps.autocontrast(image,cutoff=1)
        page_mode = "6" if mode.endswith("block") else "7"
        stream = io.BytesIO()
        image.save(stream,format="PNG")
        started = perf_counter()
        proc = subprocess.run([self.exe,"stdin","stdout","-l","eng","--oem","1","--psm",page_mode,"tsv"],
                              input=stream.getvalue(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                              timeout=30,check=True,env={**os.environ,"OMP_THREAD_LIMIT":"1"})
        self.meta["calls"] += 1
        self.meta["ocr_wall_seconds"] += perf_counter()-started
        words, scores = [], []
        for row in csv.DictReader(io.StringIO(proc.stdout.decode()),delimiter="\t",quoting=csv.QUOTE_NONE):
            if row["level"]=="5" and row["text"].strip():
                words.append(row["text"])
                scores.append(float(row["conf"]))
        return normalized(" ".join(words)), max(0.,min(scores,default=0.))

    def panel(self, split, offset=0, count=None):
        out = []
        for i in range(offset, offset+(self.n[split] if count is None else count)):
            image, target, family = self.render(split,i)
            cells, outputs = {}, {}
            for mode in ("native-line","enlarge-line","native-block"):
                first, confidence = outputs[mode] = self.recognize(image,mode)
                cells[mode+"/plain"] = Cell(confidence/100,first,(mode,))
                if confidence < self.cutoff:
                    op = "contrast-block"
                    if op not in outputs:
                        outputs[op] = self.recognize(image,op)
                    alternative, next_confidence = outputs[op]
                    answer = alternative if next_confidence > confidence else first
                    cells[mode+"/retry"] = Cell(confidence/100,answer,(mode,),(op,))
                else:
                    cells[mode+"/retry"] = cells[mode+"/plain"]
            out.append(Case(f"doc/{split}/{i}",family,target,cells,dict.fromkeys(outputs,1)))
        return out
