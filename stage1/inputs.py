"""Local input identity, independent of server, stage and absolute data paths."""
import hashlib
import json
from pathlib import Path


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def pin_models(root):
    from huggingface_hub import hf_hub_download
    path = root / "revisions.json"
    if path.exists():
        return
    config = json.loads((root / "config.json").read_text())
    pins = {}
    for key, filename in (("teacher", "model_index.json"), ("student", "unet/config.json"),
                          ("clip", "config.json")):
        repo = config[key]
        if Path(repo).is_dir():
            pins[key] = None
            continue
        file = Path(hf_hub_download(repo, filename, revision=config.get(key + "_revision")))
        snapshot = next(parent for parent in file.parents if parent.parent.name == "snapshots")
        pins[key] = snapshot.name
    write_json(path, pins)


def experiment(root):
    config = json.loads((root / "config.json").read_text())
    excluded = {"train_csv", "coco_images", "coco_annotations", "workers", "save_every"}
    core = {k: v for k, v in config.items() if k not in excluded}
    local_hashes = {}
    for key in ("teacher", "student", "clip"):
        folder = Path(config[key])
        if folder.is_dir():
            core[key] = "local"
            if folder not in local_hashes:
                h = hashlib.sha256()
                for file in sorted(folder.rglob("*")):
                    if file.is_file() and file.suffix in {".json", ".bin", ".safetensors", ".txt"}:
                        h.update(str(file.relative_to(folder)).encode())
                        with file.open("rb") as stream:
                            h.update(hashlib.file_digest(stream, "sha256").digest())
                local_hashes[folder] = h.hexdigest()
            core[key + "_hash"] = local_hashes[folder]
    digest = hashlib.sha256(json.dumps(core, sort_keys=True).encode())
    digest.update((root / "revisions.json").read_bytes())
    for name in ("train", "coco"):
        rows = json.loads((root / f"{name}.json").read_text())
        for row in rows:
            path = Path(row.pop("path"))
            with path.open("rb") as stream:
                digest.update(hashlib.file_digest(stream, "sha256").digest())
            digest.update(json.dumps(row, sort_keys=True).encode())
    return digest.hexdigest()
