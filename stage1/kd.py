import torch.nn.functional as F


def output_loss(student, teacher, method, step, total):
    if method != "kd":
        raise ValueError(method)
    return F.mse_loss(student.float(), teacher.detach().float()), 0


if __name__ == "__main__":
    import torch
    x = torch.tensor([2.0], requires_grad=True)
    loss, _ = output_loss(x, torch.zeros_like(x), "kd", 0, 3)
    loss.backward()
    assert loss.item() == 4 and x.grad.item() == 4
