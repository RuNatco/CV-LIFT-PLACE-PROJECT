"""One command per contributor. No ML imports in the launcher."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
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

    def verify(self, number):
        files = ["train.json", "coco.json", "budget.json", "images/baseline/done.json"]
        names = ["kd"]
        if number >= 2:
            names.extend(["lift", "place"])
        if number == 3:
            names.append("adaptive")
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["1", "2", "3", "all"], required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--run", default="block1")
    parser.add_argument("--runs-dir", type=Path, default=Path(os.getenv("RUNS_DIR", ROOT / "runs")))
    parser.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0,1"))
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run):
        parser.error("Use a simple run name")
    cards = [s.strip() for s in args.gpus.split(",")]
    stages = list(PLAN) if args.stage == "all" else [int(args.stage)]
    root = args.runs_dir.resolve() / (args.run + ("_smoke" if args.smoke else ""))
    if args.download and stages[0] != 1:
        parser.error("--download доступен только на стадии 1")
    if args.plan:
        print(root, cards)
        for stage in stages:
            print(stage, PLAN[stage])
        return
    if len(cards) != 2 or not all(cards) or cards[0] == cards[1]:
        parser.error("Нужны два разных GPU, например --gpus 0,1")
    if stages[0] != 1 and not (root / "stage1.done.json").is_file():
        parser.error(f"Нет результатов стадии 1 в {root}. Проверьте --runs-dir, --run и --smoke.")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Этот эксперимент уже занят другим участником")
        (root / "logs").mkdir(exist_ok=True)
        conf = root / "config.json"
        if stages[0] == 1 or args.config:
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
        ctx = Run(root, cards, args.download)
        for stage in stages:
            if stage > 1:
                if not (root / f"stage{stage-1}.done.json").is_file():
                    parser.error(f"Сначала завершите стадию {stage-1}")
                ctx.verify(stage-1)
            print(PLAN[stage], flush=True)
            importlib.import_module(f"stage{stage}.pipeline").run(ctx)
            receipt = root / f"stage{stage}.done.json"
            tmp = receipt.with_suffix(".tmp")
            tmp.write_text(json.dumps(ctx.verify(stage), indent=2))
            tmp.replace(receipt)
            print("Готово", receipt, flush=True)


if __name__ == "__main__":
    main()
