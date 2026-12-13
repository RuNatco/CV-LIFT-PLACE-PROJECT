"""CPU-only regression checks; no downloads, PyTorch, or GPU required.

Run: python3 -B -m unittest discover -s tests -v
"""
import contextlib
import csv
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    1: ("baseline", "tiny_pretrained", "kd"),
    2: ("baseline", "tiny_pretrained", "lift", "place"),
    3: ("baseline", "tiny_pretrained", "adaptive"),
}
REFERENCES = ("baseline", "tiny_pretrained")


def load_module(path):
    spec = importlib.util.spec_from_file_location("checked_module", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


class PretrainedBaselineTests(unittest.TestCase):
    def test_generators_load_pinned_initial_weights_without_training_checkpoint(self):
        class PipelineReached(Exception):
            pass

        for directory in ("stage1", "stage2", "stage3", "report"):
            for name in ("baseline", "tiny_pretrained", "adaptive"):
                with self.subTest(directory=directory, model=name):
                    common = types.ModuleType("common")
                    common.C = {"teacher": "teacher-repo", "student": "student-repo"}
                    common.RUN = Path("/unused-run")
                    common.MODELS = ("baseline", "tiny_pretrained", "adaptive")
                    common.read = Mock(return_value={"teacher": "teacher-sha", "student": "student-sha"})
                    common.save = Mock()
                    common.setup = Mock()
                    torch = types.ModuleType("torch")
                    torch.float16 = "float16"
                    diffusers = types.ModuleType("diffusers")
                    diffusers.UNet2DConditionModel = Mock()
                    diffusers.DDIMScheduler = Mock()
                    diffusers.StableDiffusionPipeline = Mock()
                    pipeline = diffusers.StableDiffusionPipeline.from_pretrained
                    pipeline.side_effect = PipelineReached
                    with patch.dict(sys.modules, {"common": common, "torch": torch, "diffusers": diffusers}):
                        generator = load_module(ROOT / directory / "generate.py")
                        args = (name, True, True) if directory == "report" else (name, True)
                        with self.assertRaises(PipelineReached):
                            generator.main(*args)
                    unet = diffusers.UNet2DConditionModel.from_pretrained
                    if name == "baseline":
                        unet.assert_not_called()
                    elif name == "tiny_pretrained":
                        unet.assert_called_once_with("student-repo", revision="student-sha",
                                                     subfolder="unet", torch_dtype="float16")
                    else:
                        unet.assert_called_once_with(common.RUN / "training/adaptive/unet",
                                                     torch_dtype="float16")
                    self.assertEqual(pipeline.call_args.args, ("teacher-repo",))
                    self.assertEqual(pipeline.call_args.kwargs["revision"], "teacher-sha")
                    if name != "baseline":
                        self.assertIs(pipeline.call_args.kwargs["unet"], unet.return_value)

    def make_stage(self, directory, stage):
        root = directory / f"stage{stage}"
        config = json.loads((ROOT / f"stage{stage}/config.json").read_text())
        config.update(eval_n=2, steps=3)
        write_json(root / "config.json", config)
        write_json(root / "budget.json", {"steps": 3})
        write_json(root / "revisions.json", {"teacher": "teacher-sha", "student": "student-sha"})
        write_json(root / "coco.json", [dict(id=i, seed=42+i, text="test prompt", path="unused")
                                       for i in range(2)])
        for name in GROUPS[stage]:
            write_json(root / f"metrics/{name}.json", dict(fid=12., clipscore=25., n=2))
            write_json(root / f"benchmark/{name}.json", dict(seconds=2. if name == "baseline" else 1.,
                       gpu=f"GPU-{stage}", peak_gib=4., unet_params=1000))
            write_json(root / f"images/{name}/done.json", {"count": 2})
            for i in range(2):
                (root / f"images/{name}/{i:05}.png").write_bytes(b"image fixture")
            if name not in REFERENCES:
                write_json(root / f"training/{name}/done.json", {"steps": 3})
                write_json(root / f"training/{name}/unet/config.json", {})
                (root / f"training/{name}/unet/diffusion_pytorch_model.safetensors").touch()
                (root / f"training/{name}/loss.csv").write_text("step,diffusion,out_mse\n3,0.2,0.1\n")
        stage_dir = ROOT / f"stage{stage}"
        modules = {name: load_module(stage_dir / f"{name}.py") for name in ("budget", "inputs", "results")}
        with patch.dict(sys.modules, modules):
            launcher = load_module(stage_dir / "launcher.py")
        self.assertEqual(launcher.MODELS, GROUPS[stage])
        ctx = launcher.Run(root, "0")
        ctx.job = Mock()
        # A completed run can be packaged without a training directory for either reference.
        for name in GROUPS[stage][2:]:
            ctx.train(name)
        with contextlib.redirect_stdout(io.StringIO()):
            ctx.evaluate()
            ctx.package("same-inputs")
        ctx.job.assert_not_called()
        summary = root / f"summary_stage{stage}"
        self.assertTrue((summary / "metrics/tiny_pretrained.json").is_file())
        self.assertTrue((summary / "images/tiny_pretrained/00000.png").is_file())
        self.assertFalse((summary / "training/tiny_pretrained").exists())
        with (root / "results.csv").open() as stream:
            self.assertEqual([r["model"] for r in csv.DictReader(stream)], list(GROUPS[stage]))
        # Updating an old run schedules only the missing evaluation, not another training.
        (root / "metrics/tiny_pretrained.json").unlink()
        (root / "benchmark/tiny_pretrained.json").unlink()
        (root / "images/tiny_pretrained/done.json").unlink()
        def finish_job(label, file, *params):
            if label == "generate_tiny_pretrained":
                write_json(root / "images/tiny_pretrained/done.json", {"count": 2})
            elif label == "benchmark_tiny_pretrained":
                write_json(root / "benchmark/tiny_pretrained.json",
                           json.loads((summary / "benchmark/tiny_pretrained.json").read_text()))
            elif label == "quality":
                self.assertEqual(params, ("tiny_pretrained",))
                write_json(root / "metrics/tiny_pretrained.json",
                           json.loads((summary / "metrics/tiny_pretrained.json").read_text()))
            else:
                self.fail(f"Unexpected job {label}")
        ctx.job.side_effect = finish_job
        with contextlib.redirect_stdout(io.StringIO()):
            ctx.evaluate()
        self.assertEqual([c.args[0] for c in ctx.job.call_args_list],
                         ["generate_tiny_pretrained", "benchmark_tiny_pretrained", "quality"])
        return root

    def test_all_stages_package_and_merge_both_references(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            roots = [self.make_stage(directory, stage) for stage in GROUPS]
            with patch.dict(sys.modules, {"results": load_module(ROOT / "report/results.py")}):
                report = load_module(ROOT / "report/run_report.py")
            expected = ["baseline", "tiny_pretrained", "kd", "lift", "place", "adaptive"]
            for rebench in (False, True):
                out = directory / ("rebench" if rebench else "merged")
                sources = roots if rebench else [p / f"summary_stage{i}" for i, p in enumerate(roots, 1)]
                argv = ["run_report.py", *map(str, sources), "--out", str(out)]
                if rebench:
                    argv.append("--rebench")
                def subprocess_stub(command, **kwargs):
                    if command[1].endswith("generate.py"):
                        write_json(out / f"final_benchmark/{command[2]}.json",
                                   dict(seconds=1., gpu="same-GPU", peak_gib=4., unet_params=1000))
                with patch.object(sys, "argv", argv), patch.object(report.subprocess, "run", side_effect=subprocess_stub) as run:
                    with contextlib.redirect_stdout(io.StringIO()):
                        report.main()
                rows = json.loads((out / "comparison.json").read_text())["rows"]
                self.assertEqual([r["model"] for r in rows], expected)
                self.assertFalse((out / "training/tiny_pretrained").exists())
                self.assertTrue((out / "images/tiny_pretrained/00000.png").exists())
                with (out / "baselines.csv").open() as stream:
                    references = list(csv.DictReader(stream))
                self.assertEqual([(r["stage"], r["model"]) for r in references],
                                 [(str(i), name) for i in GROUPS for name in REFERENCES])
                if rebench:
                    self.assertEqual([c.args[0][2] for c in run.call_args_list[:-1]], expected)
                    self.assertTrue((out / "training/adaptive/unet").is_symlink())
                else:
                    self.assertEqual(run.call_count, 1)  # Only rendering, no GPU work.


if __name__ == "__main__":
    unittest.main()
