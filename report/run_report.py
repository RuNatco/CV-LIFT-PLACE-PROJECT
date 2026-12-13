"""Combine independent summaries. No GPU or model weights needed by default."""
import argparse
import json
from pathlib import Path
import shutil

import os
import subprocess
import sys
from results import load_rows, write_csv

ROOT = Path(__file__).resolve().parent
REFERENCES = ("baseline", "tiny_pretrained")
GROUPS = {1: (*REFERENCES, "kd"), 2: (*REFERENCES, "lift", "place"),
          3: (*REFERENCES, "adaptive")}
ALL = tuple(dict.fromkeys(name for group in GROUPS.values() for name in group))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", nargs=3, type=Path, help="Stage or summary directories in order 1, 2, 3")
    parser.add_argument("--out", type=Path, default=Path("runs/comparison"))
    parser.add_argument("--rebench", action="store_true", help="Requires full stage directories")
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()
    roots = [p.resolve() for p in args.sources]
    summaries = [p if (p / "summary.json").exists() else p / f"summary_stage{i}"
                 for i, p in enumerate(roots, 1)]
    signatures = [read(path / "summary.json") for path in summaries]
    if [s["stage"] for s in signatures] != [1, 2, 3]:
        parser.error("Передайте результаты в порядке 1, 2, 3")
    if len({s["experiment"] for s in signatures}) != 1:
        parser.error("Разные входные данные, параметры или версии моделей. Сверьте config.json и revisions.json.")
    for source in summaries:
        if not all((source / folder / "tiny_pretrained.json").is_file()
                   for folder in ("metrics", "benchmark")):
            parser.error(f"{source}: нет оценки исходного Tiny. Повторите запуск стадии обновлённым кодом.")
    dest = args.out.resolve()
    if any(dest == p or p in dest.parents for p in roots):
        parser.error("Укажите отдельную папку --out вне папок стадий")
    if dest.exists() and any(dest.iterdir()):
        parser.error("Выберите новую пустую папку --out для отчёта")
    (dest / "logs").mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "budget.json", "coco.json", "revisions.json"):
        shutil.copyfile(summaries[0] / name, dest / name)

    rows, references = [], []
    for i, source in enumerate(summaries, 1):
        stage_rows = load_rows(source, GROUPS[i])
        references.extend(dict(stage=i, **row) for row in stage_rows if row["model"] in REFERENCES)
        for row in stage_rows:
            name = row["model"]
            if name in REFERENCES and i != 1:
                continue
            rows.append(row)
            shutil.copytree(source / "images" / name, dest / "images" / name)
            (dest / "metrics").mkdir(exist_ok=True)
            shutil.copyfile(source / "metrics" / f"{name}.json", dest / "metrics" / f"{name}.json")
            if name not in REFERENCES:
                folder = dest / "training" / name
                folder.mkdir(parents=True)
                shutil.copyfile(source / "training" / name / "loss.csv", folder / "loss.csv")
                if args.rebench:
                    model = roots[i-1] / "training" / name / "unet"
                    if not model.is_dir():
                        parser.error("--rebench требует каталоги стадий с весами U-Net")
                    (folder / "unet").symlink_to(model, target_is_directory=True)

    env = dict(os.environ, PROJECT_RUN=str(dest), CUDA_VISIBLE_DEVICES=args.gpu)
    if args.rebench:
        for name in ALL:
            subprocess.run([sys.executable, str(ROOT / "generate.py"), name, "--final-bench"],
                           env=env, check=True)
        rows = load_rows(dest, ALL, "final_benchmark")
    write_csv(dest / "baselines.csv", references)
    write_json(dest / "comparison.json", {"rows": rows, "rebench": args.rebench})
    subprocess.run([sys.executable, str(ROOT / "render.py")], env=env, check=True)
    print(dest / "report/report.md")


if __name__ == "__main__":
    main()
