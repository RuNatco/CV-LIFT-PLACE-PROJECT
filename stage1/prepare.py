import csv
import random
from PIL import Image, ImageOps
from common import C, ROOT, RUN, save, read


def valid(rows, n, seed):
    rows.sort(key=lambda pair: (pair[0].name, pair[1] or ""))
    random.Random(seed).shuffle(rows)
    selected = []
    for path, caption in rows:
        if not caption or not caption.strip() or not path.is_file():
            continue
        try:
            with Image.open(path) as im:
                ImageOps.exif_transpose(im).convert("RGB").load()
        except (OSError, ValueError, Image.DecompressionBombError):
            continue
        selected.append({"path": str(path.resolve()), "text": caption.strip()})
        if len(selected) == n:
            return selected
    raise ValueError(f"Годных пар {len(selected)}, нужно {n}. Проверьте пути и CSV.")


train = ROOT / C["train_csv"]
with train.open(encoding="utf-8-sig", newline="") as f:
    rows = []
    for r in csv.DictReader(f):
        name = r.get("file_name") or r.get("image") or r.get("path") or r.get("filename")
        if not name:
            raise ValueError("Нужен столбец file_name")
        rows.append((train.parent / name, r.get("text") or r.get("caption")))
train_rows = valid(rows, C["train_n"], C["seed"])
ann = read(ROOT / C["coco_annotations"])
captions = {}
for r in ann["annotations"]:
    captions.setdefault(r["image_id"], r["caption"])
pairs = [(ROOT / C["coco_images"] / r["file_name"], captions[r["id"]])
         for r in ann["images"] if r["id"] in captions]
test = valid(pairs, C["eval_n"], C["seed"])
if {r["path"] for r in train_rows} & {r["path"] for r in test}:
    raise ValueError("Совпали пути train и eval")
for i, row in enumerate(test):
    row.update(id=i, seed=C["seed"] + i)
save(RUN / "train.json", train_rows)
save(RUN / "coco.json", test)
print("LAION / COCO", len(train_rows), len(test))
