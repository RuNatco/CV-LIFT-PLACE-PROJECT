"""Optional public data download. Python 3.11.9+ with tarfile data filter."""
import csv
import json
import shutil
import tarfile
import zipfile
from pathlib import Path
from urllib.request import urlopen

from common import RUN

data = RUN / "data"
cache = data / "downloads"
cache.mkdir(parents=True, exist_ok=True)


def fetch(url):
    path = cache / url.rsplit("/", 1)[-1]
    if not path.exists():
        print("Downloading", url, flush=True)
        tmp = path.with_suffix(".part")
        with urlopen(url, timeout=120) as src, tmp.open("wb") as out:
            shutil.copyfileobj(src, out)
        tmp.replace(path)
    return path


def laion():
    target = data / "laion"
    if (target / "metadata.csv").exists():
        return
    archive = fetch("https://netspresso-research-code-release.s3.us-east-2.amazonaws.com/"
                    "data/improved_aesthetics_6.5plus/preprocessed_11k.tar.gz")
    directory = cache / "laion11k"
    with tarfile.open(archive) as src:
        src.extractall(directory, filter="data")
    files = sorted(directory.rglob("metadata.*"))
    if not files:
        raise FileNotFoundError(f"Нет metadata.csv или metadata.jsonl в {directory}")
    target.mkdir(exist_ok=True)
    count = 0
    with (target / "metadata.tmp").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["file_name", "text"])
        for path in files:
            if path.suffix not in (".csv", ".jsonl"):
                continue
            with path.open(encoding="utf-8-sig", newline="") as f:
                rows = csv.DictReader(f) if path.suffix == ".csv" else (json.loads(l) for l in f)
                for r in rows:
                    img = (path.parent / r["file_name"]).resolve()
                    text = r.get("text") or r.get("caption")
                    if img.is_relative_to(directory.resolve()) and img.is_file() and text:
                        writer.writerow([img, text])
                        count += 1
    if not count:
        raise ValueError(f"Проверьте содержимое {directory}")
    (target / "metadata.tmp").replace(target / "metadata.csv")
    print("LAION pairs:", count)


def coco():
    root = data / "coco"
    for name, prefix in [("annotations/annotations_trainval2014.zip", "annotations/captions_val2014.json"),
                         ("zips/val2014.zip", "val2014/")]:
        archive = fetch("https://s3.amazonaws.com/images.cocodataset.org/" + name)
        with zipfile.ZipFile(archive) as src:
            for item in src.infolist():
                if item.filename.startswith(prefix) and not item.is_dir():
                    path = root / item.filename
                    if not path.resolve().is_relative_to(root.resolve()):
                        raise ValueError(item.filename)
                    if not path.exists() or path.stat().st_size != item.file_size:
                        src.extract(item, root)


if __name__ == "__main__":
    laion()
    coco()
