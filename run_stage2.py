"""Independent experiment: SD 2.1 baseline, LIFT and LIFT + PLACE."""
from shared.launcher import launch


def run(ctx):
    ctx.job("check_lift_place", "stage2/check.py")
    ctx.train("lift")
    ctx.train("place")


if __name__ == "__main__":
    launch(2, run)
