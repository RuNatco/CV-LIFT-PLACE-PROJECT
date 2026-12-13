"""Independent experiment: SD 2.1 baseline and ordinary KD."""
from shared.launcher import launch


def run(ctx):
    ctx.job("check_kd", "stage1/kd.py")
    ctx.train("kd")


if __name__ == "__main__":
    launch(1, run)
