"""
Stage 1 training throughput and GPU-time profile, measured on the real trainer.

Builds the trainer as train_stage1 does (same --config and overrides) and runs
Stage1Trainer.train_epoch on a step-limited loader, so the numbers cover everything a
training micro-batch does: data loading, the training strategy (colour jitter, reference
blur, VAE encodes), forward and backward, the losses, the optimizer, EMA and logging.
Validation and checkpointing are not run.

Reports:
    samples/s over --steps micro-batches, after --warmup micro-batches that are not timed
    the share of that time the main process waited for the DataLoader
    peak GPU memory
    with --profile N: GPU kernel time per component over N further micro-batches
        (torch.profiler), and a Chrome trace (open it in https://ui.perfetto.dev)

The results are printed and written to <out-dir>/profile.json.

Usage (one GPU):
    python -m flash_lips.scripts.tools.profile_training --config t4 run.character=synth_smoke \\
        --steps 40 --warmup 8 --profile 8 --out-dir /tmp/profile
"""

import argparse
import json
import logging
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable, Optional

import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, record_function
from torch.utils.data import DataLoader, RandomSampler

from flash_lips.scripts.training import training_strategy
from flash_lips.scripts.training.stage1_trainer import Stage1Trainer
from flash_lips.scripts.training.train_config import dump_config, parse_args_and_load
from flash_lips.scripts.training.train_stage1 import (
    build_trainer,
    make_datasets,
    make_train_loader,
    seed_everything,
)

logger = logging.getLogger(__name__)


class StepLimitedLoader:
    """Iterates a DataLoader once and times the micro-batches from index `warmup` on.

    ``len()`` is the loader's length, as Stage1Trainer.train_epoch expects. CUDA is
    synchronised when the timed window opens (before micro-batch `warmup` is handed out)
    and when it closes (when the trainer asks for the batch after the last one), so the
    window covers exactly the GPU work of the timed micro-batches.

    Args:
        loader:   the DataLoader to iterate.
        warmup:   micro-batches handed out before the timed window opens.
        device:   the CUDA device to synchronise.
        on_batch: called with the micro-batch index before each micro-batch is handed out.
    """

    def __init__(self, loader: DataLoader, warmup: int, device: torch.device,
                 on_batch: Optional[Callable[[int], None]] = None):
        self.loader = loader
        self.warmup = warmup
        self.device = device
        self.on_batch = on_batch
        self.t_start: Optional[float] = None
        self.t_end: Optional[float] = None
        self.data_wait = 0.0

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self):
        it = iter(self.loader)
        i = 0
        while True:
            t = time.perf_counter()
            try:
                batch = next(it)
            except StopIteration:
                break
            wait = time.perf_counter() - t
            if i == self.warmup:
                torch.cuda.synchronize(self.device)
                self.t_start = time.perf_counter()
            elif i > self.warmup:
                self.data_wait += wait
            if self.on_batch is not None:
                self.on_batch(i)
            yield batch
            i += 1
        torch.cuda.synchronize(self.device)
        self.t_end = time.perf_counter()

    @property
    def elapsed(self) -> float:
        return self.t_end - self.t_start


# Components of a micro-batch, in report order. Forward ranges wrap a module call or a
# method; backward ranges open when a module's output gradient is ready and close when
# its input gradient is (full backward hooks).
FORWARD_LABELS = (
    "colour jitter", "reference blur", "lips encoder fwd", "vae encode",
    "unet fwd", "vae decode fwd", "vgg19 fwd", "facenet fwd",
)
BACKWARD_LABELS = ("unet bwd", "vae decoder bwd", "vgg19 bwd", "facenet bwd")
STEP_LABELS = ("grad unscale + clip", "optimizer step", "ema update")


class _Ranges:
    """Opens and closes named torch.profiler ranges from hooks (a stack per label)."""

    def __init__(self):
        self._open = defaultdict(list)

    def enter(self, label: str) -> None:
        rf = record_function(label)
        rf.__enter__()
        self._open[label].append(rf)

    def exit(self, label: str) -> None:
        self._open[label].pop().__exit__(None, None, None)


def annotate(trainer: Stage1Trainer) -> Callable[[], None]:
    """Wrap the trainer's components in profiler ranges; return a function that unwraps them."""
    ranges = _Ranges()
    undo: list[Callable[[], None]] = []
    editor, criterion = trainer.visual_editor, trainer.criterion

    def wrap_attr(owner, name: str, label: str) -> None:
        had_own = name in vars(owner)
        original = getattr(owner, name)

        def wrapped(*args, **kwargs):
            with record_function(label):
                return original(*args, **kwargs)

        setattr(owner, name, wrapped)
        if had_own:
            undo.append(lambda: setattr(owner, name, original))
        else:
            # An instance attribute shadowing a class method: removing it restores the method.
            undo.append(lambda: delattr(owner, name))

    def wrap_module(module: torch.nn.Module, fwd_label: Optional[str], bwd_label: Optional[str]) -> None:
        handles = []
        if fwd_label is not None:
            handles += [
                module.register_forward_pre_hook(lambda m, a: ranges.enter(fwd_label)),
                module.register_forward_hook(lambda m, a, o: ranges.exit(fwd_label)),
            ]
        if bwd_label is not None:
            handles += [
                module.register_full_backward_pre_hook(lambda m, g: ranges.enter(bwd_label)),
                module.register_full_backward_hook(lambda m, gi, go: ranges.exit(bwd_label)),
            ]
        undo.append(lambda: [h.remove() for h in handles])

    wrap_attr(training_strategy, "apply_color_jitter", "colour jitter")
    wrap_attr(training_strategy, "corrupt_reference_mouth", "reference blur")
    wrap_attr(editor, "encode", "vae encode")
    wrap_attr(editor, "decode", "vae decode fwd")
    # The lips encoder's inputs need no gradient, so a full backward hook would close at
    # once: its (small) backward is left in "other".
    wrap_module(trainer.lips_encoder, "lips encoder fwd", None)
    wrap_module(editor.unet, "unet fwd", "unet bwd")
    wrap_module(editor.vae.decoder, None, "vae decoder bwd")
    if criterion.use_vgg:
        wrap_module(criterion.vgg, "vgg19 fwd", "vgg19 bwd")
    if criterion.use_vggface:
        wrap_module(criterion.vggface, "facenet fwd", "facenet bwd")

    if trainer.scaler is not None:
        wrap_attr(trainer.scaler, "unscale_", "grad unscale + clip")
    wrap_attr(torch.nn.utils, "clip_grad_norm_", "grad unscale + clip")
    opt_handles = [
        trainer.optimizer.register_step_pre_hook(lambda o, a, k: ranges.enter("optimizer step")),
        trainer.optimizer.register_step_post_hook(lambda o, a, k: ranges.exit("optimizer step")),
    ]
    undo.append(lambda: [h.remove() for h in opt_handles])
    wrap_attr(trainer, "_update_ema", "ema update")

    def unwrap() -> None:
        for fn in reversed(undo):
            fn()

    return unwrap


def gpu_breakdown(prof: torch.profiler.profile, n_steps: int) -> dict:
    """GPU kernel milliseconds per micro-batch, per labelled range.

    Each kernel counts once, for the innermost labelled range around the CPU op that
    launched it (backward ranges can contain other modules' backward ops, e.g. the
    identity net's inside VGG19's); kernels outside every range are "other".
    """
    labels = FORWARD_LABELS + BACKWARD_LABELS + STEP_LABELS
    per_label = {label: 0.0 for label in labels + ("other",)}
    for evt in prof.events():
        if evt.device_type != DeviceType.CPU or not evt.kernels:
            continue
        node, label = evt, "other"
        while node is not None:
            if node.name in per_label:
                label = node.name
                break
            node = node.cpu_parent
        per_label[label] += sum(k.duration for k in evt.kernels) / 1000.0 / n_steps
    other = per_label.pop("other")
    total = sum(per_label.values()) + other
    return {"per_component_ms": per_label, "other_ms": other, "gpu_kernel_ms": total}


def _parse(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    p = argparse.ArgumentParser(
        description="Stage 1 throughput and GPU-time profile on the real trainer. "
                    "Other arguments (--config NAME, key=value) go to the trainer's config.",
    )
    p.add_argument("--steps", type=int, default=40, help="Timed micro-batches (default: %(default)s)")
    p.add_argument("--warmup", type=int, default=8, help="Untimed micro-batches first (default: %(default)s)")
    p.add_argument("--profile", type=int, default=0, metavar="N",
                   help="Also profile N micro-batches with torch.profiler (default: off)")
    p.add_argument("--out-dir", type=Path, required=True,
                   help="Directory for profile.json, the trace and the throwaway checkpoint/log dirs")
    return p.parse_known_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args, config_args = _parse(sys.argv[1:] if argv is None else argv)
    cfg = parse_args_and_load(config_args)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logger.info("Resolved config:\n%s", dump_config(cfg))
    if not torch.cuda.is_available():
        raise RuntimeError("profile_training needs a CUDA GPU")

    device = torch.device("cuda")
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir, log_dir = out_dir / "checkpoints", out_dir / "logs"
    if ckpt_dir.exists() and any(ckpt_dir.iterdir()):
        raise FileExistsError(f"{ckpt_dir} is not empty: the trainer would resume from it. Use a new --out-dir.")
    ckpt_dir.mkdir(exist_ok=True)
    log_dir.mkdir(exist_ok=True)

    seed_everything(cfg.run.seed)
    train_dataset, _ = make_datasets(cfg)
    trainer, _ = build_trainer(cfg, device, ckpt_dir, log_dir, editor_mask=train_dataset.editor_mask,
                               crop=train_dataset.crop)
    batch_size = cfg.training.batch_size

    def loader_for(n_batches: int) -> DataLoader:
        sampler = RandomSampler(train_dataset, num_samples=n_batches * batch_size)
        return make_train_loader(cfg, train_dataset, sampler=sampler)

    torch.cuda.reset_peak_memory_stats(device)
    timed = StepLimitedLoader(loader_for(args.warmup + args.steps), args.warmup, device)
    trainer.train_epoch(timed)
    samples_per_s = args.steps * batch_size / timed.elapsed
    result = {
        "config": {
            "strategy": cfg.training.strategy,
            "cross_fraction": cfg.training.cross_fraction,
            "cross_reference": cfg.training.cross_reference,
            "cross_targets": cfg.training.cross_targets,
            "batch_size": batch_size,
            "gradient_accumulation_steps": cfg.training.gradient_accumulation_steps,
            "num_workers": cfg.dataloader.num_workers,
            "precomputed_latents": train_dataset.has_precomputed_latents,
            "gpu": torch.cuda.get_device_name(device),
        },
        "warmup": args.warmup,
        "steps": args.steps,
        "samples_per_s": samples_per_s,
        "s_per_microbatch": timed.elapsed / args.steps,
        "data_wait_fraction": timed.data_wait / timed.elapsed,
        "peak_allocated_gb": torch.cuda.max_memory_allocated(device) / 1024 ** 3,
        "peak_reserved_gb": torch.cuda.max_memory_reserved(device) / 1024 ** 3,
    }

    if args.profile > 0:
        # Two micro-batches settle the new loader and the hooks before recording.
        schedule = torch.profiler.schedule(wait=1, warmup=1, active=args.profile, repeat=1)
        with torch.profiler.profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], schedule=schedule,
        ) as prof:
            unwrap = annotate(trainer)
            try:
                trainer.train_epoch(StepLimitedLoader(
                    loader_for(args.profile + 2), 0, device, on_batch=lambda i: prof.step() if i else None,
                ))
                prof.step()
            finally:
                unwrap()
        result["profile"] = gpu_breakdown(prof, args.profile)
        result["profile"]["steps"] = args.profile
        prof.export_chrome_trace(str(out_dir / "trace.json"))

    _report(result)
    (out_dir / "profile.json").write_text(json.dumps(result, indent=2))
    logger.info("Wrote %s", out_dir / "profile.json")


def _report(result: dict) -> None:
    c = result["config"]
    print()
    print("=" * 72)
    strategy = c['strategy'] if c['cross_fraction'] is None else f"{c['strategy']} {c['cross_fraction']}"
    if c['strategy'] != "self_recon":
        strategy += f", {c['cross_reference']} cross reference, {c['cross_targets']} cross targets"
    print(f"  Stage 1 profile: {strategy}, batch {c['batch_size']} (accum {c['gradient_accumulation_steps']}), "
          f"latents={'yes' if c['precomputed_latents'] else 'no'}, {c['num_workers']} workers, {c['gpu']}")
    print("=" * 72)
    print(f"  samples/s           {result['samples_per_s']:8.2f}   "
          f"({result['s_per_microbatch']:.3f} s per micro-batch, {result['steps']} timed after {result['warmup']})")
    print(f"  DataLoader wait     {100 * result['data_wait_fraction']:7.1f} %")
    print(f"  peak GPU memory     {result['peak_allocated_gb']:7.2f} GB allocated, "
          f"{result['peak_reserved_gb']:.2f} GB reserved")
    prof = result.get("profile")
    if prof:
        wall_ms = 1000 * result["s_per_microbatch"]
        print("-" * 72)
        print(f"  GPU kernel time per micro-batch over {prof['steps']} micro-batches (torch.profiler)")
        for label, ms in prof["per_component_ms"].items():
            print(f"    {label:<22} {ms:8.1f} ms  {100 * ms / prof['gpu_kernel_ms']:5.1f} %")
        print(f"    {'other':<22} {prof['other_ms']:8.1f} ms  {100 * prof['other_ms'] / prof['gpu_kernel_ms']:5.1f} %")
        print(f"    {'all kernels':<22} {prof['gpu_kernel_ms']:8.1f} ms  "
              f"= {100 * prof['gpu_kernel_ms'] / wall_ms:.0f} % of the timed wall time per micro-batch")
    print("=" * 72)


if __name__ == "__main__":
    main()
