"""Adaptive PLACE. Reference: Hyun-s/LIFT_PLACE, BK_SDM_EXP/src/kd_t2i.py."""
import torch
import torch.nn.functional as F


def regression_loss(student, teacher, k):
    x = student.float().flatten(2)
    y = teacher.detach().float().flatten(2)
    if x.size(-1) % k:
        raise ValueError(f"Spatial size must be divisible by {k}")
    order = (x.detach() - y).square().argsort(dim=-1)
    x = x.gather(-1, order).unflatten(-1, (-1, k))
    y = y.gather(-1, order).unflatten(-1, (-1, k))
    mx, my = x.mean(-1, True), y.mean(-1, True)
    dx = x - mx
    slope = (dx * (y - my)).sum(-1, True) / (dx.square().sum(-1, True) + 1e-8)
    shift = my - slope * mx
    coarse = (slope - 1).abs().mean() + shift.abs().mean()
    residual = F.mse_loss(slope.detach() * x + shift.detach(), y)
    return coarse + (1 - coarse.detach()).clamp_min(0) * residual, k


def group_size(step, total):
    if not 0 <= step < total:
        raise ValueError((step, total))
    return (64, 32, 16)[3 * step // total]


def output_loss(student, teacher, method, step, total):
    if method != "adaptive":
        raise ValueError(method)
    return regression_loss(student, teacher, group_size(step, total))


if __name__ == "__main__":
    assert [group_size(i, 3) for i in range(3)] == [64, 32, 16]
    x = torch.randn(2, 4, 8, 8, requires_grad=True)
    for i in range(3):
        value, k = output_loss(x, torch.randn_like(x), "adaptive", i, 3)
        assert k == group_size(i, 3)
        assert torch.autograd.grad(value, x)[0].isfinite().all()
