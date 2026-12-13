"""Independent experiment: SD 2.1 baseline, LIFT and LIFT + PLACE."""
from launcher import launch


def run(ctx):
    ctx.job("check_lift_place", "check.py")
    ctx.train("lift")
    ctx.train("place")


if __name__ == "__main__":
    launch(run)
