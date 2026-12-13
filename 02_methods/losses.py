"""Output distillation. Reference: Hyun-s/LIFT_PLACE, BK_SDM_EXP/src/kd_t2i.py."""
import torch
import torch.nn.functional as F


def group_size(method, step, total, area):
    # step is zero-based, measured in optimizer updates.
    if method == "lift":
        return area
    if method == "place":
        return 16
    if method == "adaptive":
        return (64, 32, 16)[min(2, 3 * step // total)]
    raise ValueError(method)


def output_loss(student, teacher, method, step, total):
    x, y = student.float().flatten(2), teacher.detach().float().flatten(2)
    if method == "kd":
        return F.mse_loss(x, y), 0
    k = group_size(method, step, total, x.size(-1))
    if x.size(-1) % k:
        raise ValueError(f"Spatial size must be divisible by {k}")
    if method != "lift":
        order = (x.detach() - y).square().argsort(dim=-1)
        x, y = x.gather(-1, order), y.gather(-1, order)
    x, y = x.unflatten(-1, (-1, k)), y.unflatten(-1, (-1, k))
    mx, my = x.mean(-1, True), y.mean(-1, True)
    dx = x - mx
    slope = (dx * (y - my)).sum(-1, True) / (dx.square().sum(-1, True) + 1e-8)
    shift = my - slope * mx
    coarse = (slope - 1).abs().mean() + shift.abs().mean()
    residual = F.mse_loss(slope.detach() * x + shift.detach(), y)
    weight = (1 - coarse.detach()).clamp_min(0)
    return coarse + weight * residual, k
