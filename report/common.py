from pathlib import Path
import json
import os
import random

ROOT = Path(__file__).resolve().parent
RUN = Path(os.environ.get("PROJECT_RUN", ROOT / "runs/default"))
C = json.loads((RUN / "config.json").read_text())
METHODS = ["kd", "lift", "place", "adaptive"]
MODELS = ["baseline", "tiny_pretrained", *METHODS]


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def setup():
    import torch
    import numpy as np
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Нужна CUDA с поддержкой BF16")
    random.seed(C["seed"])
    np.random.seed(C["seed"])
    torch.manual_seed(C["seed"])
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
