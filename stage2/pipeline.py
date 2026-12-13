def run(ctx):
    ctx.job(0, "check_lift_place", "stage2/check.py")
    ctx.pair(lambda: ctx.train(0, "lift"), lambda: ctx.train(1, "place"))
