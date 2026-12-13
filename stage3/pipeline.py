from common import MODELS


def run(ctx):
    ctx.job(0, "check_adaptive", "stage3/adaptive.py")

    def adaptive():
        ctx.train(0, "adaptive")
        ctx.generate(0, "adaptive")

    def other_students():
        for name in ("kd", "lift", "place"):
            ctx.generate(1, name)

    ctx.pair(adaptive, other_students)

    def benchmark():
        for name in MODELS:
            if not (ctx.root / "benchmark" / (name + ".json")).is_file():
                ctx.job(0, "bench_" + name, "shared/generate.py", name, "--bench")

    def metrics():
        missing = [m for m in MODELS if not (ctx.root / "metrics" / (m + ".json")).is_file()]
        if missing:
            ctx.job(1, "quality", "stage3/metrics.py", *missing)

    ctx.pair(benchmark, metrics)
    ctx.job(0, "report", "stage3/report.py")
    print(ctx.root / "report/report.md")
