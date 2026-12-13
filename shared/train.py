import argparse
import csv
import time
import random

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from PIL import Image, ImageOps
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from transformers import CLIPTokenizer, CLIPTextModel
from common import C, RUN, METHODS, read, save, setup
from stage1.kd import output_loss
from shared.worker import train_rows


class Pairs(Dataset):
    def __init__(self, rows, tokenizer):
        self.rows = rows
        self.ids = tokenizer([r["text"] for r in rows], padding="max_length",
                             truncation=True, max_length=tokenizer.model_max_length,
                             return_tensors="pt").input_ids
        self.transform = T.Compose([T.Resize(512, interpolation=T.InterpolationMode.BICUBIC),
                                    T.CenterCrop(512), T.ToTensor(), T.Normalize([.5]*3, [.5]*3)])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        with Image.open(self.rows[index]["path"]) as im:
            pixels = self.transform(ImageOps.exif_transpose(im).convert("RGB"))
        return pixels, self.ids[index]


def batches(size, start, stop):
    # Rebuild epoch permutations independently of worker count and restart position.
    micro = C["micro_batch"]
    epoch, pos = divmod(start * C["batch"], size)
    pool = list(range(size))
    random.Random(C["seed"] + epoch).shuffle(pool)
    for _ in range((stop - start) * (C["batch"] // micro)):
        indices = []
        while len(indices) < micro:
            take = min(micro - len(indices), size - pos)
            indices.extend(pool[pos:pos + take])
            pos += take
            if pos == size:
                epoch, pos = epoch + 1, 0
                pool = list(range(size))
                random.Random(C["seed"] + epoch).shuffle(pool)
        yield indices


def features(net):
    # Tiny drops the deepest level. Align only shared outer blocks by resolution.
    acts = {}
    def capture(i):
        def hook(module, inputs, output):
            acts[i] = output[0] if isinstance(output, tuple) else output
        return hook
    for i, block in enumerate([net.down_blocks[0], net.down_blocks[1],
                               net.up_blocks[-2], net.up_blocks[-1]]):
        block.register_forward_hook(capture(i))
    return acts


def train(method, pilot):
    if method == "kd":
        loss_fn = output_loss
    elif method == "adaptive":
        from stage3.adaptive import output_loss as loss_fn
    else:
        from stage2.losses import output_loss as loss_fn
    setup()
    folder = RUN / ("pilot" if pilot else "training") / method
    folder.mkdir(exist_ok=True, parents=True)
    total = C["warmup"] + C["pilot"] if pilot else read(RUN / "budget.json")["steps"]
    teacher_id = C["teacher"]
    tokenizer = CLIPTokenizer.from_pretrained(teacher_id, subfolder="tokenizer")
    data = Pairs(train_rows(RUN), tokenizer)
    noise_schedule = DDPMScheduler.from_pretrained(teacher_id, subfolder="scheduler")
    def frozen(cls, name):
        return cls.from_pretrained(teacher_id, subfolder=name, torch_dtype=torch.bfloat16
                                   ).requires_grad_(False).eval().cuda()
    vae = frozen(AutoencoderKL, "vae")
    text = frozen(CLIPTextModel, "text_encoder")
    teacher = frozen(UNet2DConditionModel, "unet")
    student = UNet2DConditionModel.from_pretrained(C["student"], subfolder="unet").train().cuda()
    assert student.config.cross_attention_dim == teacher.config.cross_attention_dim
    tf, sf = features(teacher), features(student)
    opt = torch.optim.AdamW(student.parameters(), lr=C["lr"], fused=True)
    start = 0
    state = folder / "latest.pt"
    if not pilot and state.exists():
        ck = torch.load(state, map_location="cpu", weights_only=True)
        assert ck["total"] == total
        student.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start = ck["step"]
        del ck
    loader = DataLoader(data, batch_sampler=batches(len(data), start, total),
                        num_workers=C["workers"], pin_memory=True)
    it = iter(loader)
    accum = C["batch"] // C["micro_batch"]
    log = folder / "loss.csv"
    header = ["step", "total", "diffusion", "output", "features", "out_mse", "K", "seconds"]
    old = []
    if start and log.exists():
        with log.open() as f:
            old = [r for r in csv.reader(f) if r and r[0].isdigit() and int(r[0]) <= start]
    with log.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows([header, *old])
        torch.cuda.reset_peak_memory_stats()
        elapsed = 0.
        for step in range(start, total):
            torch.cuda.synchronize()
            tic = time.perf_counter()
            torch.manual_seed(C["seed"] + step)
            opt.zero_grad(set_to_none=True)
            stats = torch.zeros(5, device="cuda")
            for _ in range(accum):
                pixels, ids = next(it)
                with torch.no_grad():
                    z = vae.encode(pixels.to("cuda", torch.bfloat16)).latent_dist.sample().float()
                    z = z * vae.config.scaling_factor
                    cond = text(ids.cuda())[0]
                    noise = torch.randn_like(z)
                    ts = torch.randint(noise_schedule.config.num_train_timesteps,
                                       (z.size(0),), device="cuda")
                    noisy = noise_schedule.add_noise(z, noise, ts).bfloat16()
                    pred_type = noise_schedule.config.prediction_type
                    if pred_type == "epsilon":
                        target = noise
                    elif pred_type == "v_prediction":
                        target = noise_schedule.get_velocity(z, noise, ts)
                    else:
                        raise ValueError(pred_type)
                    ref = teacher(noisy, ts, cond).sample.float()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = student(noisy, ts, cond).sample.float()
                diffusion = F.mse_loss(pred, target)
                out, k = loss_fn(pred, ref, method, step, total)
                assert len(sf) == len(tf) == 4
                for i in sf:
                    assert sf[i].shape == tf[i].shape, (i, sf[i].shape, tf[i].shape)
                feat = sum(F.mse_loss(sf[i].float(), tf[i].float()) for i in sf)
                loss = diffusion + C["output_weight"] * out + C["feature_weight"] * feat
                (loss / accum).backward()
                stats += torch.stack([loss, diffusion, out, feat, F.mse_loss(pred, ref)]).detach() / accum
                sf.clear()
                tf.clear()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            torch.cuda.synchronize()
            duration = time.perf_counter() - tic
            if step >= C["warmup"]:
                elapsed += duration
            writer.writerow([step + 1, *stats.tolist(), k, duration])
            f.flush()
            if step % 20 == 0:
                print(method, step + 1, total, stats.tolist(), duration, flush=True)
            if not pilot and ((step + 1) % C["save_every"] == 0 or step + 1 == total):
                tmp = folder / "next.pt"
                torch.save(dict(model=student.state_dict(), opt=opt.state_dict(),
                                step=step+1, total=total), tmp)
                tmp.replace(state)
    if not pilot:
        student.save_pretrained(folder / "unet", safe_serialization=True)
    save(folder / "done.json", {"steps": total, "s_per_step": elapsed / C["pilot"] if pilot else None,
                                 "peak_gib": torch.cuda.max_memory_allocated() / 2**30})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("method", choices=METHODS)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    train(args.method, args.pilot)
