"""Independent experiment: SD 2.1 baseline and Adaptive PLACE."""
from launcher import launch


def run(ctx):
    ctx.job("check_adaptive", "adaptive.py")
    ctx.train("adaptive")


if __name__ == "__main__":
    launch(run)
