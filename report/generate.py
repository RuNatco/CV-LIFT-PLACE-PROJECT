import argparse
import statistics
import time
import torch
from diffusers import StableDiffusionPipeline, UNet2DConditionModel, DDIMScheduler
from common import C, MODELS, RUN, read, save, setup


def main(name, bench, final):
    setup()
    pins = read(RUN / "revisions.json")
    kwargs = {}
    if name == "tiny_pretrained":
        # Same initial U-Net as training; keep the teacher's VAE/text encoder and sampler.
        kwargs["unet"] = UNet2DConditionModel.from_pretrained(
            C["student"], revision=pins["student"], subfolder="unet", torch_dtype=torch.float16)
    elif name != "baseline":
        kwargs["unet"] = UNet2DConditionModel.from_pretrained(
            RUN / "training" / name / "unet", torch_dtype=torch.float16)
    pipe = StableDiffusionPipeline.from_pretrained(C["teacher"], torch_dtype=torch.float16,
                                                 revision=pins["teacher"],
                                                 **kwargs).to("cuda")
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    records = read(RUN / "coco.json")

    @torch.inference_mode()
    def sample(rows):
        return pipe(prompt=[r["text"] for r in rows], height=512, width=512,
                    generator=[torch.Generator(device="cuda").manual_seed(r["seed"]) for r in rows],
                    guidance_scale=C["guidance"], num_inference_steps=C["inference_steps"],
                    eta=0.).images

    if bench or final:
        for _ in range(3):
            sample(records[:1])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for i in range(C["bench_n"]):
            tic = time.perf_counter()
            sample([records[i % len(records)]])
            torch.cuda.synchronize()
            times.append(time.perf_counter() - tic)
        save(RUN / ("final_benchmark" if final else "benchmark") / f"{name}.json",
             dict(seconds=statistics.median(times), samples=times, gpu=torch.cuda.get_device_name(),
                  peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                  unet_params=sum(p.numel() for p in pipe.unet.parameters())))
        return
    folder = RUN / "images" / name
    folder.mkdir(parents=True, exist_ok=True)
    batch = C["generation_batch"]
    for i in range(0, len(records), batch):
        rows = records[i:i+batch]
        paths = [folder / f"{r['id']:05}.png" for r in rows]
        if all(p.is_file() for p in paths):
            continue
        images = sample(rows)
        assert len(images) == len(paths)
        for im, path in zip(images, paths):
            tmp = path.with_suffix(".tmp")
            im.save(tmp, format="PNG")
            tmp.replace(path)
        print(name, i + len(rows), flush=True)
    save(folder / "done.json", {"count": len(records)})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=MODELS)
    p.add_argument("--bench", action="store_true")
    p.add_argument("--final-bench", action="store_true")
    args = p.parse_args()
    main(args.name, args.bench, args.final_bench)
