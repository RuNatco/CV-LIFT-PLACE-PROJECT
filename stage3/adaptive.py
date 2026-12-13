from stage2.losses import regression_loss


def group_size(step, total):
    if not 0 <= step < total:
        raise ValueError((step, total))
    return (64, 32, 16)[3 * step // total]


def output_loss(student, teacher, method, step, total):
    if method != "adaptive":
        raise ValueError(method)
    return regression_loss(student, teacher, group_size(step, total))


if __name__ == "__main__":
    import torch
    assert [group_size(i, 3) for i in range(3)] == [64, 32, 16]
    x = torch.randn(2, 4, 8, 8, requires_grad=True)
    for i in range(3):
        value, k = output_loss(x, torch.randn_like(x), "adaptive", i, 3)
        assert k == group_size(i, 3)
        assert torch.autograd.grad(value, x)[0].isfinite().all()
