"""Train Adaptive PLACE remotely or locally, evaluate on the benchmark server."""
from shared.launcher import launch
from shared.worker import validate_worker


def run(ctx):
    if ctx.mode == "finish":
        validate_worker(ctx.root)
    else:
        ctx.job(0, "check_adaptive", "stage3/adaptive.py")
        ctx.train(0, "adaptive")
        if ctx.mode == "worker":
            validate_worker(ctx.root, seal=True)
            print("Готово для передачи:", ctx.root / "training/adaptive")
            return
    ctx.generate(0, "adaptive")
    ctx.evaluate(3)
    ctx.job(0, "report", "stage3/report.py")
    print(ctx.root / "report/report.md")


if __name__ == "__main__":
    launch(3, run)
