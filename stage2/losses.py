"""Output distillation. Reference: Hyun-s/LIFT_PLACE, BK_SDM_EXP/src/kd_t2i.py."""
import torch
import torch.nn.functional as F


def output_loss(student, teacher, method, step, total):
    if method not in ("lift", "place"):
        raise ValueError(method)
    return regression_loss(student, teacher, None if method == "lift" else 16)


def regression_loss(student, teacher, group):
    x, y = student.float().flatten(2), teacher.detach().float().flatten(2)
    k = x.size(-1) if group is None else group
    if x.size(-1) % k:
        raise ValueError(f"Spatial size must be divisible by {k}")
    if group is not None:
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
