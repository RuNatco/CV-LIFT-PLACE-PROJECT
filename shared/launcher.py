"""One command per contributor. No ML imports in the launcher."""
import argparse
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from shared.results import load_rows, write_csv

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {1: ("baseline", "kd"), 2: ("lift", "place"), 3: ("adaptive",)}
PLAN = {
    1: "LAION/COCO → SD 2.1 baseline (GPU A) + pilot and ordinary KD (GPU B)",
    2: "LIFT (GPU A) + LIFT/PLACE (GPU B)",
    3: "Adaptive PLACE + generation → benchmark and metrics → report and slides",
}


class Run:
    def __init__(self, root, cards, download):
        self.root, self.cards, self.download = root, cards, download
        os.environ["PROJECT_RUN"] = str(root)
        self.env = dict(os.environ, TOKENIZERS_PARALLELISM="false",
                        PYTHONPATH=os.pathsep.join([str(ROOT), os.getenv("PYTHONPATH", "")]))
        self.env.setdefault("OMP_NUM_THREADS", "4")

    def job(self, gpu, label, file, *params):
        log = self.root / "logs" / (label + ".log")
        print(f"{time.strftime('%H:%M:%S')} GPU {self.cards[gpu]} {label} → {log}", flush=True)
        with log.open("a") as out:
            result = subprocess.run([sys.executable, "-u", file, *params], cwd=ROOT,
                                    env=dict(self.env, CUDA_VISIBLE_DEVICES=self.cards[gpu]),
                                    stdout=out, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"{label} exited {result.returncode}: {log}")

    @staticmethod
    def pair(left, right):
        with ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(fn) for fn in (left, right)]
            for job in jobs:
                job.result()

    def train(self, gpu, name, pilot=False):
        section = "pilot" if pilot else "training"
        directory = self.root / section / name
        if not (directory / "done.json").is_file() or (
                not pilot and not (directory / "unet/config.json").is_file()):
            self.job(gpu, section + "_" + name, "shared/train.py", name,
                     *(["--pilot"] if pilot else []))

    def generate(self, gpu, name):
        self.job(gpu, "generate_" + name, "shared/generate.py", name)

    def evaluate(self, number):
        names = GROUPS[number]

        def benchmark():
            for name in names:
                if not (self.root / "benchmark" / f"{name}.json").is_file():
                    self.job(0, "bench_" + name, "shared/generate.py", name, "--bench")

        def metrics():
            missing = [m for m in names if not (self.root / "metrics" / f"{m}.json").is_file()]
            if missing:
                self.job(1, f"quality_stage{number}", "shared/metrics.py", *missing)

        self.pair(benchmark, metrics)
        rows = load_rows(self.root, names)
        path = self.root / f"stage{number}" / "results.csv"
        write_csv(path, rows)
        print(path.read_text(), flush=True)

    def verify(self, number):
        files = ["train.json", "coco.json", "budget.json"]
        names = []
        for i in range(1, number + 1):
            files.append(f"stage{i}/results.csv")
            for model in GROUPS[i]:
                files.extend([f"images/{model}/done.json", f"metrics/{model}.json",
                              f"benchmark/{model}.json"])
                if model != "baseline":
                    names.append(model)
        if number == 3:
            files.extend(["report/report.md", "report/results.csv", "report/slides.html"])
        for name in names:
            files.extend("training/" + name + "/" + f for f in
                         ["done.json", "loss.csv", "unet/config.json", "unet/diffusion_pytorch_model.safetensors"])
        missing = [p for p in files if not (self.root / p).is_file()]
        if missing:
            raise RuntimeError(f"Неполный результат стадии {number}: {missing}")
        steps = json.loads((self.root / "budget.json").read_text())["steps"]
        for name in names:
            done = json.loads((self.root / "training" / name / "done.json").read_text())
            if done["steps"] != steps:
                raise RuntimeError(f"Число шагов {name} отличается от budget.json")
        return {"stage": number, "trained": names, "steps": steps, "files": files}


def launch(stage, execute):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    parser.add_argument("--run", default="block1")
    parser.add_argument("--runs-dir", type=Path, default=Path(os.getenv("RUNS_DIR", ROOT / "runs")))
    parser.add_argument("--gpus")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    if stage == 1:
        parser.add_argument("--download", action="store_true")
        parser.add_argument("--export-worker", action="store_true")
    parser.set_defaults(mode="local")
    if stage == 3:
        mode = parser.add_mutually_exclusive_group()
        mode.add_argument("--train-only", action="store_const", const="worker", dest="mode")
        mode.add_argument("--finish", action="store_const", const="finish", dest="mode")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run):
        parser.error("Use a simple run name")
    worker = args.mode == "worker"
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0" if worker else "0,1")
    cards = [s.strip() for s in (args.gpus or visible).split(",")]
    if worker and not args.gpus:
        cards = cards[:1]
    root = args.runs_dir.resolve() / (args.run + ("_smoke" if args.smoke else ""))
    if args.plan:
        if worker:
            print(root, cards, "Adaptive PLACE → training/adaptive/worker.json")
            return
        print(root, cards, PLAN[stage])
        print("Оценка:", ", ".join(GROUPS[stage]), "→", root / f"stage{stage}/results.csv")
        return
    if worker and (len(cards) != 1 or not cards[0]):
        parser.error("Для --train-only нужна одна карта, например --gpus 0")
    if not worker and (len(cards) != 2 or not all(cards) or cards[0] == cards[1]):
        parser.error("На основном сервере нужны две карты, например --gpus 0,1")
    if worker:
        for item in ("config.json", "train.json", "budget.json"):
            if not (root / item).is_file():
                parser.error(f"Нет {root / item}. Передайте содержимое worker/ с первого сервера.")
    elif stage != 1 and not (root / "stage1.done.json").is_file():
        parser.error(f"Нет результатов стадии 1 в {root}. Проверьте --runs-dir, --run и --smoke.")
    root.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        locks = [] if worker else [".lock"]
        if stage == 3:
            locks.append(".adaptive.lock")
        for lockname in locks:
            lock = stack.enter_context((root / lockname).open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.error("Эта часть эксперимента уже запущена")
        (root / "logs").mkdir(exist_ok=True)
        conf = root / "config.json"
        if stage == 1 or args.config:
            cfg = json.loads((args.config or ROOT / "config.json").read_text())
            if args.smoke:
                cfg.update(train_n=8, eval_n=4, warmup=1, pilot=1, micro_batch=1,
                           batch=2, workers=0, steps=3, generation_batch=2,
                           inference_steps=2, bench_n=2, save_every=2)
            if cfg["batch"] % cfg["micro_batch"] or cfg["pilot"] < 1 or cfg["eval_n"] < 2:
                parser.error("Проверьте batch, micro_batch, pilot и eval_n")
            if conf.exists() and json.loads(conf.read_text()) != cfg:
                parser.error("Параметры изменились. Задайте другое имя --run")
            if not conf.exists():
                conf.write_text(json.dumps(cfg, indent=2))
        ctx = Run(root, cards, getattr(args, "download", False))
        ctx.mode = args.mode
        ctx.export_worker = getattr(args, "export_worker", False)
        if worker:
            execute(ctx)
            return
        if stage > 1:
            if not (root / f"stage{stage-1}.done.json").is_file():
                parser.error(f"Сначала завершите стадию {stage-1}")
            ctx.verify(stage-1)
        print(PLAN[stage], flush=True)
        execute(ctx)
        receipt = root / f"stage{stage}.done.json"
        tmp = receipt.with_suffix(".tmp")
        tmp.write_text(json.dumps(ctx.verify(stage), indent=2))
        tmp.replace(receipt)
        print("Готово", receipt, flush=True)
