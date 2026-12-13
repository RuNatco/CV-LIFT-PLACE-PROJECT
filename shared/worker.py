"""Portable inputs for a single-GPU Adaptive PLACE worker."""
import hashlib
import json
from pathlib import Path
import shutil

INPUTS = ("config.json", "budget.json", "train.json")
OUTPUTS = ("loss.csv", "done.json", "unet/config.json",
           "unet/diffusion_pytorch_model.safetensors")


def experiment(root):
    digest = hashlib.sha256()
    for name in INPUTS:
        digest.update((root / name).read_bytes())
    return digest.hexdigest()


def export_inputs(root):
    folder = root / "worker"
    folder.mkdir(exist_ok=True)
    tag = folder / "ready.txt"
    fingerprint = experiment(root)
    if tag.exists():
        if tag.read_text() != fingerprint:
            raise RuntimeError("Устаревший набор worker. Выберите новое имя эксперимента.")
        return
    for name in INPUTS:
        shutil.copyfile(root / name, folder / name)
    images = folder / "samples"
    images.mkdir(exist_ok=True)
    for i, row in enumerate(json.loads((root / "train.json").read_text())):
        shutil.copyfile(row["path"], images / f"{i:06d}")
    tag.write_text(fingerprint)
    print("Готово для переноса:", folder, flush=True)


def train_rows(root):
    rows = json.loads((root / "train.json").read_text())
    if (root / "samples").is_dir():
        if (root / "ready.txt").read_text() != experiment(root):
            raise RuntimeError("Передача входных данных не завершена")
        for i, row in enumerate(rows):
            row["path"] = str(root / "samples" / f"{i:06d}")
    return rows


def validate_worker(root, *, seal=False):
    model = root / "training/adaptive"
    for filename in OUTPUTS:
        if not (model / filename).is_file():
            raise FileNotFoundError(model / filename)
    if json.loads((model / "done.json").read_text())["steps"] != json.loads(
            (root / "budget.json").read_text())["steps"]:
        raise RuntimeError("Бюджет Adaptive PLACE не совпадает")
    receipt = model / "worker.json"
    weights = model / OUTPUTS[-1]
    with weights.open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    info = {"experiment": experiment(root), "weights": checksum}
    if seal:
        tmp = receipt.with_suffix(".tmp")
        tmp.write_text(json.dumps(info))
        tmp.replace(receipt)
    elif not receipt.is_file() or json.loads(receipt.read_text()) != info:
        raise RuntimeError("Проверьте worker.json, веса Adaptive PLACE и имя эксперимента")
