"""One self-contained experiment per student. No cross-stage state or waits."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from shared.budget import budget
from shared.inputs import experiment, pin_models, write_json
from shared.results import load_rows, write_csv

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {1: ("baseline", "kd"), 2: ("baseline", "lift", "place"),
          3: ("baseline", "adaptive")}
ALL = tuple(dict.fromkeys(name for group in GROUPS.values() for name in group))


class Run:
    def __init__(self, root, card):
        self.root, self.card = root, card
        self.env = dict(os.environ, PROJECT_RUN=str(root), CUDA_VISIBLE_DEVICES=card,
                        TOKENIZERS_PARALLELISM="false",
                        PYTHONPATH=os.pathsep.join([str(ROOT), os.getenv("PYTHONPATH", "")]))
        self.env.setdefault("OMP_NUM_THREADS", "4")

    def job(self, label, file, *params):
        log = self.root / "logs" / (label + ".log")
        print(f"{time.strftime('%H:%M:%S')} GPU {self.card} {label} → {log}", flush=True)
        with log.open("a") as out:
            subprocess.run([sys.executable, "-u", file, *params], cwd=ROOT, env=self.env,
                           stdout=out, stderr=subprocess.STDOUT, check=True)

    def prepare(self, config, download):
        path = self.root / "config.json"
        if path.exists() and json.loads(path.read_text()) != config:
            raise ValueError("Изменились параметры. Используйте новое имя --run.")
        write_json(self.root / "budget.json", budget(config))
        write_json(path, config)
        if download and not (self.root / "data.ready").exists():
            self.job("download", "shared/download.py")
            (self.root / "data.ready").touch()
        if not all((self.root / f"{s}.json").exists() for s in ("train", "coco")):
            self.job("prepare", "shared/prepare.py")
        pin_models(self.root)
        digest = experiment(self.root)
        identity = self.root / "experiment.json"
        if identity.exists() and json.loads(identity.read_text())["id"] != digest:
            raise ValueError("Входные данные изменились. Используйте новое имя --run.")
        write_json(identity, {"id": digest})
        return digest

    def train(self, name):
        directory = self.root / "training" / name
        if not all((directory / f).is_file() for f in
                   ("done.json", "unet/config.json", "unet/diffusion_pytorch_model.safetensors")):
            self.job("training_" + name, "shared/train.py", name)

    def bench(self, name, final=False):
        directory = "final_benchmark" if final else "benchmark"
        if not (self.root / directory / f"{name}.json").is_file():
            self.job(directory + "_" + name, "shared/generate.py", name,
                     "--final-bench" if final else "--bench")

    def evaluate(self, stage):
        names = GROUPS[stage]
        for name in names:
            if not (self.root / "images" / name / "done.json").is_file():
                self.job("generate_" + name, "shared/generate.py", name)
            self.bench(name)
        missing = [m for m in names if not (self.root / "metrics" / f"{m}.json").is_file()]
        if missing:
            self.job("quality", "shared/metrics.py", *missing)
        path = self.root / "results.csv"
        write_csv(path, load_rows(self.root, names))
        print(path.read_text(), flush=True)

    def package(self, stage, digest):
        # Standalone summary: no original images, optimizer, or weights.
        dest = self.root / f"summary_stage{stage}"
        dest.mkdir(exist_ok=True)
        def copy(relative):
            path = dest / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.root / relative, path)

        for file in ("budget.json", "revisions.json", "results.csv"):
            copy(file)
        cfg = json.loads((self.root / "config.json").read_text())
        for key in ("train_csv", "coco_images", "coco_annotations"):
            cfg.pop(key, None)
        write_json(dest / "config.json", cfg)
        examples = json.loads((self.root / "coco.json").read_text())[:5]
        for row in examples:
            row.pop("path")
        write_json(dest / "coco.json", examples)
        for name in GROUPS[stage]:
            copy(f"metrics/{name}.json")
            copy(f"benchmark/{name}.json")
            for row in examples:
                copy(f"images/{name}/{row['id']:05}.png")
            if name != "baseline":
                done = json.loads((self.root / "training" / name / "done.json").read_text())
                if done["steps"] != cfg["steps"]:
                    raise ValueError(f"{name}: неверное число шагов")
                copy(f"training/{name}/loss.csv")
        write_json(dest / "summary.json", dict(stage=stage, experiment=digest))
        print("Результаты для отчёта:", dest)


def launch(stage, execute):
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="block1")
    parser.add_argument("--runs-dir", type=Path, default=Path(os.getenv("RUNS_DIR", ROOT / "runs")))
    parser.add_argument("--gpu")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    data = parser.add_mutually_exclusive_group()
    data.add_argument("--local-data", action="store_true", help="Use paths from config.json")
    data.add_argument("--download", action="store_true", help="Download data (default)")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run):
        parser.error("Use a simple run name")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")
    card = args.gpu if args.gpu is not None else visible[int(stage == 2 and len(visible) > 1)]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", card):
        parser.error("Укажите один GPU, например --gpu 0")
    root = args.runs_dir.resolve() / (args.run + ("_smoke" if args.smoke else "")) / f"stage{stage}"
    cfg = json.loads(args.config.read_text())
    if not args.local_data:
        cfg.update(train_csv=str(root / "data/laion/metadata.csv"),
                   coco_images=str(root / "data/coco/val2014"),
                   coco_annotations=str(root / "data/coco/annotations/captions_val2014.json"))
    if args.smoke:
        cfg.update(train_n=8, eval_n=4, micro_batch=1, batch=2, workers=0, steps=3,
                   generation_batch=2, inference_steps=2, bench_n=2, save_every=2)
    if args.plan:
        print(root, "GPU", card, GROUPS[stage], budget(cfg))
        return
    (root / "logs").mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Эта стадия уже запущена.")
        ctx = Run(root, card)
        digest = ctx.prepare(cfg, not args.local_data)
        execute(ctx)
        ctx.evaluate(stage)
        ctx.package(stage, digest)
