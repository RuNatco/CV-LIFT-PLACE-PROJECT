"""Read cached measurements without importing ML libraries."""
import csv
import json


def load_rows(root, names, timing="benchmark"):
    def load(folder, name):
        return json.loads((root / folder / f"{name}.json").read_text())

    count = json.loads((root / "config.json").read_text())["eval_n"]
    baseline = load(timing, "baseline")
    rows = []
    for name in names:
        quality = load("metrics", name)
        speed = load(timing, name)
        if quality["n"] != count:
            raise ValueError(f"{name}: число пар COCO отличается от настроек")
        if timing == "final_benchmark" and speed["gpu"] != baseline["gpu"]:
            raise ValueError(f"{name}: для замеров нужна та же модель GPU, что у baseline")
        rows.append(dict(model=name, fid=quality["fid"], clipscore=quality["clipscore"],
                         seconds=speed["seconds"], peak_gib=speed["peak_gib"], gpu=speed["gpu"],
                         params_M=speed["unet_params"] / 1e6,
                         speedup=baseline["seconds"] / speed["seconds"]))
    return rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)
