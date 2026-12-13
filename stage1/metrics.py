import sys
import torch
from torchmetrics.image.fid import FrechetInceptionDistance
from torchvision.transforms.functional import pil_to_tensor
from transformers import CLIPModel, CLIPProcessor
from PIL import Image, ImageOps
from common import C, MODELS, RUN, read, save, setup


def load(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def fid_input(images):
    return torch.stack([pil_to_tensor(ImageOps.fit(im, (256, 256), Image.Resampling.BICUBIC))
                        for im in images]).cuda()


@torch.inference_mode()
def evaluate(names):
    setup()
    records = read(RUN / "coco.json")
    revision = read(RUN / "revisions.json")["clip"]
    batch = C["metric_batch"]
    groups = [records[i:i+batch] for i in range(0, len(records), batch)]
    fid = FrechetInceptionDistance(feature=2048, reset_real_features=False).cuda()
    for rows in groups:
        fid.update(fid_input([load(r["path"]) for r in rows]), real=True)
    processor = CLIPProcessor.from_pretrained(C["clip"], revision=revision)
    clip = CLIPModel.from_pretrained(C["clip"], revision=revision).eval().cuda()
    for name in names:
        assert name in MODELS
        folder = RUN / "images" / name
        assert read(folder / "done.json")["count"] == len(records)
        scores = []
        for rows in groups:
            images = [load(folder / f"{r['id']:05}.png") for r in rows]
            fid.update(fid_input(images), real=False)
            inputs = processor(text=[r["text"] for r in rows], images=images,
                               truncation=True, max_length=77, padding=True, return_tensors="pt")
            out = clip(**inputs.to("cuda"))
            scores.extend((out.image_embeds * out.text_embeds).sum(-1).cpu().tolist())
        cosine = sum(scores) / len(scores)
        result = dict(fid=fid.compute().item(), clipscore=max(0., 100*cosine),
                      cosine=cosine, per_image_cosine=scores, n=len(scores))
        save(RUN / "metrics" / f"{name}.json", result)
        print(name, result["fid"], result["clipscore"], flush=True)
        fid.reset()


if __name__ == "__main__":
    evaluate(sys.argv[1:] or MODELS)
