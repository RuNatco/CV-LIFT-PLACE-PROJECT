"""Independent experiment: SD 2.1 baseline and ordinary KD."""
from launcher import launch


def run(ctx):
    ctx.job("check_kd", "kd.py")
    ctx.train("kd")


if __name__ == "__main__":
    launch(run)
