import torch
from stage2.losses import output_loss

torch.manual_seed(3)
x = torch.randn(2, 4, 8, 8, requires_grad=True)
for method in ("lift", "place"):
    same, _ = output_loss(x, x.detach(), method, 0, 3)
    assert same.item() < 1e-5
    loss, _ = output_loss(x, torch.randn_like(x), method, 1, 3)
    grad, = torch.autograd.grad(loss, x)
    assert grad.isfinite().all() and grad.abs().sum() > 0
affine, _ = output_loss(x, 2 * x.detach() + 1, "lift", 0, 1)
torch.testing.assert_close(affine, torch.tensor(2.0))
print("Loss checks OK")
