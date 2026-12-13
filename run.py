"""Single-node two-GPU launcher. Only the standard library is needed for --plan."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
STAGES = ["prepare", "pilot", "train", "generate", "evaluate", "report"]
METHODS = ["kd", "lift", "place", "adaptive"]
MODELS = ["baseline", *METHODS]
TRAIN = "03_training/train.py"
GEN = "04_generation/generate.py"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--run", default="block1")
    parser.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0,1"))
    parser.add_argument("--stage", choices=STAGES + ["all"], default="all")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run):
        parser.error("Use a simple run name")
    cards = [s.strip() for s in args.gpus.split(",")]
    if len(cards) != 2 or not all(cards) or cards[0] == cards[1]:
        parser.error("Нужны два разных GPU, например --gpus 0,1")
    cfg = json.loads(args.config.read_text())
    if args.smoke:
        cfg.update(train_n=8, eval_n=4, warmup=1, pilot=1, micro_batch=1,
                   batch=2, workers=0, steps=3, generation_batch=2,
                   inference_steps=2, bench_n=2, save_every=2)
    if cfg["batch"] % cfg["micro_batch"] or cfg["pilot"] < 1 or cfg["eval_n"] < 2:
        parser.error("Проверьте batch, micro_batch, pilot и eval_n")
    run = ROOT / "runs" / (args.run + ("_smoke" if args.smoke else ""))
    stages = STAGES if args.stage == "all" else [args.stage]
    if args.plan:
        print(run, cards, stages, cfg)
        print("GPU A: baseline, pilot kd/lift, train kd/place, generate kd/lift, benchmark all")
        print("GPU B: pilot place/adaptive, train lift/adaptive, generate place/adaptive, metrics all")
        print("Actual training pairs: kd + lift, then place + adaptive")
        return
    run.mkdir(parents=True, exist_ok=True)
    lock = (run / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    logs = run / "logs"
    logs.mkdir(exist_ok=True)
    conf = run / "config.json"
    if conf.exists() and json.loads(conf.read_text()) != cfg:
        parser.error("Параметры изменились. Задайте другое имя --run")
    conf.write_text(json.dumps(cfg, indent=2))
    env = dict(os.environ, PROJECT_RUN=str(run), TOKENIZERS_PARALLELISM="false",
               PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "02_methods"),
                                           os.environ.get("PYTHONPATH", "")]))
    env.setdefault("OMP_NUM_THREADS", "4")

    def job(gpu, label, file, *params):
        logfile = logs / (label + ".log")
        print(f"{time.strftime('%H:%M:%S')} GPU {cards[gpu]} {label} → {logfile}", flush=True)
        with logfile.open("a") as out:
            result = subprocess.run([sys.executable, "-u", file, *params], cwd=ROOT,
                                    env=dict(env, CUDA_VISIBLE_DEVICES=cards[gpu]),
                                    stdout=out, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"{label} exited {result.returncode}: {logfile}")

    def pair(left, right):
        with ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(fn) for fn in (left, right)]
            for j in jobs:
                j.result()

    def training(gpu, m, pilot=False):
        section = "pilot" if pilot else "training"
        if not (run / section / m / "done.json").exists():
            job(gpu, section + "_" + m, TRAIN, m, *(["--pilot"] if pilot else []))

    def gen(gpu, names):
        for m in names:
            if not (run / "images" / m / "done.json").exists():
                job(gpu, "generate_" + m, GEN, m)

    def pilots(gpu, names):
        for m in names:
            training(gpu, m, True)

    def benchmark():
        for m in MODELS:
            if not (run / "benchmark" / (m + ".json")).exists():
                job(0, "bench_" + m, GEN, m, "--bench")

    def metrics():
        missing = [m for m in MODELS if not (run / "metrics" / (m + ".json")).exists()]
        if missing:
            job(1, "quality", "05_evaluation/metrics.py", *missing)

    for stage in stages:
        print("Stage:", stage, flush=True)
        if stage == "prepare":
            if not (run / "coco.json").exists():
                job(0, "data", "01_data/prepare.py")
            job(0, "loss_checks", "02_methods/check.py")
        elif stage == "pilot":
            def first():
                gen(0, ["baseline"])
                pilots(0, METHODS[:2])
            pair(first, lambda: pilots(1, METHODS[2:]))
            job(0, "budget", "03_training/budget.py")
            print((run / "budget.json").read_text())
        elif stage == "train":
            for a, b in [("kd", "lift"), ("place", "adaptive")]:
                pair(lambda: training(0, a), lambda: training(1, b))
        elif stage == "generate":
            pair(lambda: gen(0, METHODS[:2]), lambda: gen(1, METHODS[2:]))
        elif stage == "evaluate":
            pair(benchmark, metrics)
        elif stage == "report":
            job(0, "report", "06_report/report.py")
            print(run / "report/report.md")


if __name__ == "__main__":
    main()
