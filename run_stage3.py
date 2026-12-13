"""Independent experiment: SD 2.1 baseline and Adaptive PLACE."""
from shared.launcher import launch


def run(ctx):
    ctx.job("check_adaptive", "stage3/adaptive.py")
    ctx.train("adaptive")


if __name__ == "__main__":
    launch(3, run)
