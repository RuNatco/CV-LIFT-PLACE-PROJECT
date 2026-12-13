"""Prepare the data, generate SD 2.1, train KD and compare both models."""
from shared.launcher import launch
from shared.worker import export_inputs


def run(ctx):
    if ctx.download:
        ctx.job(0, "download", "stage1/download.py")
    if not all((ctx.root / p).is_file() for p in ("train.json", "coco.json")):
        ctx.job(0, "prepare", "stage1/prepare.py")
    ctx.job(0, "check_kd", "stage1/kd.py")

    def ordinary_kd():
        if not (ctx.root / "budget.json").exists():
            ctx.train(1, "kd", pilot=True)
            ctx.job(1, "budget", "stage1/budget.py")
        print((ctx.root / "budget.json").read_text(), flush=True)
        if ctx.export_worker:
            export_inputs(ctx.root)
        ctx.train(1, "kd")
        ctx.generate(1, "kd")

    ctx.pair(lambda: ctx.generate(0, "baseline"), ordinary_kd)
    ctx.evaluate(1)


if __name__ == "__main__":
    launch(1, run)
