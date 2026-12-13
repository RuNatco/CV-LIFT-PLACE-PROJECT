"""Train and generate in parallel, then evaluate LIFT and LIFT + PLACE."""
from shared.launcher import launch


def run(ctx):
    ctx.job(0, "check_lift_place", "stage2/check.py")

    def student(gpu, name):
        ctx.train(gpu, name)
        ctx.generate(gpu, name)

    ctx.pair(lambda: student(0, "lift"), lambda: student(1, "place"))
    ctx.evaluate(2)


if __name__ == "__main__":
    launch(2, run)
