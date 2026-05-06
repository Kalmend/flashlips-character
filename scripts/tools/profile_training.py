"""
Training pipeline profiler.

Measures time and throughput at each stage of the training loop so you can
identify the bottleneck before optimising:

    DataLoader throughput   (are workers / disk the bottleneck?)
    Host→Device transfer    (pin_memory / batch-size effects)
    Lips Encoder forward    (blendshape MLP + mouth-crop CNN)
    VAE encode ×3           (frozen; target, masked-target, reference)
    UNet forward            (trainable core of Visual Editor)
    Loss computation        (L1 latent/pixel + VGG perceptual)
    Backward pass
    Optimiser step

Usage:
    python -m flash_lips.scripts.tools.profile_training --name <character>

    # Sweep workers to find the sweet spot
    python -m flash_lips.scripts.tools.profile_training --name <character> --num-workers 0
    python -m flash_lips.scripts.tools.profile_training --name <character> --num-workers 8

    # Also export a chrome://tracing JSON (open in chrome://tracing or Perfetto)
    python -m flash_lips.scripts.tools.profile_training --name <character> --torch-profile

    # Benchmark gradient checkpointing VRAM/speed tradeoff
    python -m flash_lips.scripts.tools.profile_training --name <character> --gradient-checkpointing

    # Benchmark torch.compile speedup (first run is slow due to JIT)
    python -m flash_lips.scripts.tools.profile_training --name <character> --compile

Output:
    Console table with mean ± std timings (ms) and % of measured batch time.
    With --torch-profile: profile_<character>_<timestamp>.json in the CWD.
"""

import argparse
import datetime
import logging
import statistics
import time
from contextlib import contextmanager
from pathlib import Path
from typing import List, Optional

import torch
from torch.utils.data import DataLoader

_ROOT = Path(__file__).parents[2]  # flash_lips/

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Timing helpers
# ---------------------------------------------------------------------------

class Timer:
    """Accumulates wall-clock (and optional CUDA-sync) timings for one stage."""

    def __init__(self, name: str, use_cuda: bool):
        self.name = name
        self.use_cuda = use_cuda
        self.samples: List[float] = []

    @contextmanager
    def measure(self):
        if self.use_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        yield
        if self.use_cuda:
            torch.cuda.synchronize()
        self.samples.append((time.perf_counter() - t0) * 1000)  # ms

    def stats(self) -> dict:
        if not self.samples:
            return {"mean_ms": 0.0, "std_ms": 0.0, "total_ms": 0.0, "n": 0}
        return {
            "mean_ms": statistics.mean(self.samples),
            "std_ms": statistics.stdev(self.samples) if len(self.samples) > 1 else 0.0,
            "total_ms": sum(self.samples),
            "n": len(self.samples),
        }


def _fmt(stats: dict) -> str:
    return (
        f"{stats['mean_ms']:8.2f} ± {stats['std_ms']:6.2f} ms"
        f"  (total {stats['total_ms']/1000:.2f}s, n={stats['n']})"
    )


# ---------------------------------------------------------------------------
# Profiler
# ---------------------------------------------------------------------------

def profile_training_pipeline(
    character_name: str,
    data_root: Path = _ROOT / "data/characters",
    batch_size: int = 4,
    num_workers: int = 4,
    n_warmup_batches: int = 3,
    n_profile_batches: int = 20,
    device: Optional[torch.device] = None,
    use_torch_profile: bool = False,
    use_compile: bool = True,
    use_gradient_checkpointing: bool = False,
) -> None:
    """Run a short profiling loop and print a per-stage timing breakdown."""
    from flash_lips.scripts.data.visual_editor_dataset import VisualEditorDataset
    from flash_lips.scripts.models import FlashLipsEncoder, VisualEditor
    from flash_lips.scripts.models.config import FLASHLIPS_ENCODER_CONFIG, VISUAL_EDITOR_CONFIG
    from flash_lips.scripts.training.losses import VisualEditorLoss

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    use_amp = use_cuda

    logger.info(
        f"Profiling — character={character_name}  device={device}"
        f"  batch_size={batch_size}  num_workers={num_workers}"
        + ("  compile=ON" if use_compile else "")
        + ("  grad_ckpt=ON" if use_gradient_checkpointing else "")
    )

    # ---- Dataset & DataLoader -----------------------------------------------
    dataset = VisualEditorDataset(character_name, data_root, split="train")
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_cuda,
        persistent_workers=(num_workers > 0),
        prefetch_factor=2 if num_workers > 0 else None,
    )

    # ---- Models -------------------------------------------------------------
    logger.info("Building models (VAE download may take a moment on first run)...")
    lips_encoder = FlashLipsEncoder().to(device)
    lips_encoder.train()

    visual_editor = VisualEditor(
        z_lips_dim=FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM,
        vae_model_id=VISUAL_EDITOR_CONFIG.VAE_MODEL_ID,
        freeze_vae=VISUAL_EDITOR_CONFIG.FREEZE_VAE,
        use_gradient_checkpointing=use_gradient_checkpointing,
    ).to(device)
    visual_editor.train()

    criterion = VisualEditorLoss().to(device)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    trainable = list(lips_encoder.parameters()) + list(visual_editor.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=1e-4)

    if use_compile and torch.cuda.is_available():
        try:
            import triton  # noqa: F401
            backend_desc = "inductor/reduce-overhead"
            _compile = lambda m: torch.compile(m, mode='reduce-overhead')  # noqa: E731
        except ImportError:
            backend_desc = "cudagraphs (Triton not available)"
            _compile = lambda m: torch.compile(m, backend='cudagraphs')  # noqa: E731
        logger.info("Compiling lips_encoder and visual_editor.unet (%s, first batch will be slow)...", backend_desc)
        lips_encoder = _compile(lips_encoder)
        visual_editor.unet = _compile(visual_editor.unet)

    # ---- Timers (one per stage) ---------------------------------------------
    # DataLoader uses wall-clock only (no CUDA work happens here).
    t_loader   = Timer("dataloader",     use_cuda=False)
    t_transfer = Timer("host→device",    use_cuda)
    t_encoder  = Timer("lips_encoder",   use_cuda)   # blendshape MLP + mouth CNN
    t_vae      = Timer("vae_encode×3",   use_cuda)   # frozen; target + masked + ref
    t_unet     = Timer("unet_forward",   use_cuda)   # trainable UNet
    t_loss     = Timer("loss_compute",   use_cuda)
    t_backward = Timer("backward",       use_cuda)
    t_optim    = Timer("optim_step",     use_cuda)

    total_frames = 0
    wall_start = time.perf_counter()

    # ---- Optional torch.profiler -------------------------------------------
    prof = None
    if use_torch_profile:
        prof = torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                *(
                    [torch.profiler.ProfilerActivity.CUDA]
                    if use_cuda
                    else []
                ),
            ],
            schedule=torch.profiler.schedule(
                wait=1,
                warmup=n_warmup_batches,
                active=n_profile_batches,
                repeat=1,
            ),
            record_shapes=True,
            profile_memory=True,
            with_stack=False,
        )
        prof.__enter__()

    # ---- Main loop ----------------------------------------------------------
    loader_iter = iter(loader)
    for step in range(n_warmup_batches + n_profile_batches):
        is_warmup = step < n_warmup_batches

        # -- DataLoader (host only) --
        with t_loader.measure():
            try:
                batch = next(loader_iter)
            except StopIteration:
                loader_iter = iter(loader)
                batch = next(loader_iter)

        # -- Host → Device --
        with t_transfer.measure():
            target        = batch["target"].to(device, non_blocking=True)
            target_masked = batch["target_masked"].to(device, non_blocking=True)
            reference     = batch["reference"].to(device, non_blocking=True)
            mouth_mask    = batch["mouth_mask"].to(device, non_blocking=True)
            lips_mask     = batch["lips_mask"].to(device, non_blocking=True)
            blendshapes   = batch["blendshapes"].to(device, non_blocking=True)
            # Pre-computed latents (None when precompute_latents.py has not been run)
            z_gt        = batch["z_target"].to(device, non_blocking=True)        if "z_target"        in batch else None
            z_gt_masked = batch["z_target_masked"].to(device, non_blocking=True) if "z_target_masked" in batch else None
            z_ref       = batch["z_reference"].to(device, non_blocking=True)     if "z_reference"     in batch else None
            if use_cuda:
                torch.cuda.synchronize()

        optimizer.zero_grad(set_to_none=True)

        # -- Lips Encoder: blendshape MLP + mouth-crop CNN --
        with t_encoder.measure():
            with torch.amp.autocast("cuda", enabled=use_amp):
                z_lips = lips_encoder(blendshapes, target, mouth_mask)

        # -- VAE encode ×3 — skipped when pre-computed latents are available --
        with t_vae.measure():
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
                if z_gt is None:
                    z_gt        = visual_editor.encode(target,        deterministic=True)
                if z_gt_masked is None:
                    z_gt_masked = visual_editor.encode(target_masked, deterministic=True)
                if z_ref is None:
                    z_ref       = visual_editor.encode(reference,     deterministic=True)
                # Explicit sync so timer measures actual GPU work (near-zero when using cached latents)
                if use_cuda:
                    torch.cuda.synchronize()

        # -- UNet forward --
        with t_unet.measure():
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = visual_editor(
                    target_masked, reference, z_lips,
                    ref_mouth_mask=None,
                    z_masked=z_gt_masked,
                    z_ref=z_ref,
                    return_latent=True,
                )
            pred, z_pred = out.image, out.z_out

        # -- Loss --
        with t_loss.measure():
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss_dict = criterion(pred, target, z_pred, z_gt, mouth_mask, lips_mask)
                loss = loss_dict["total"]

        # -- Backward --
        with t_backward.measure():
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

        # -- Optimiser --
        with t_optim.measure():
            if scaler is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()

        if not is_warmup:
            total_frames += target.size(0)

        if prof is not None:
            prof.step()

    wall_elapsed = time.perf_counter() - wall_start

    if prof is not None:
        prof.__exit__(None, None, None)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = f"profile_{character_name}_{ts}.json"
        prof.export_chrome_trace(out_path)
        logger.info(f"Chrome trace saved → {out_path}")

    # ---- Drop warmup samples ------------------------------------------------
    all_timers = [t_loader, t_transfer, t_encoder, t_vae, t_unet, t_loss, t_backward, t_optim]
    for t in all_timers:
        t.samples = t.samples[n_warmup_batches:]

    batch_total_ms = sum(t.stats()["mean_ms"] for t in all_timers)
    throughput = total_frames / max(wall_elapsed, 1e-6)

    # ---- Report -------------------------------------------------------------
    print()
    print("=" * 78)
    print(f"  Training pipeline profile — {character_name}")
    print(f"  device={device}  batch_size={batch_size}  num_workers={num_workers}  amp={use_amp}"
          + ("  compile=ON" if use_compile else "") + ("  grad_ckpt=ON" if use_gradient_checkpointing else ""))
    print(f"  profiled {n_profile_batches} batches ({total_frames} frames after warmup)")
    print("=" * 78)
    print(f"  {'Stage':<20}  {'mean ± std':>32}  {'% batch':>8}")
    print("-" * 78)
    for t in all_timers:
        s = t.stats()
        pct = s["mean_ms"] / max(batch_total_ms, 1e-6) * 100
        print(f"  {t.name:<20}  {_fmt(s)}  {pct:7.1f}%")
    print("-" * 78)
    print(f"  {'SUM (measured)':<20}  {batch_total_ms:8.2f} ms/batch")
    print(f"  {'Throughput':<20}  {throughput:8.1f} frames/s  ({throughput/batch_size:.1f} batches/s)")

    if use_cuda:
        mem_alloc    = torch.cuda.max_memory_allocated(device) / 1024**3
        mem_reserved = torch.cuda.max_memory_reserved(device) / 1024**3
        print(
            f"  {'Peak GPU mem':<20}  {mem_alloc:.2f} GB allocated"
            f" / {mem_reserved:.2f} GB reserved"
        )
    print("=" * 78)

    _print_hints(all_timers, batch_total_ms, num_workers)


def _print_hints(timers: List[Timer], batch_total_ms: float, num_workers: int) -> None:
    """Print bottleneck-specific optimisation hints."""
    stats = {t.name: t.stats()["mean_ms"] for t in timers}

    def pct(name: str) -> float:
        return stats.get(name, 0.0) / max(batch_total_ms, 1e-6) * 100

    loader_pct   = pct("dataloader")
    transfer_pct = pct("host→device")
    encoder_pct  = pct("lips_encoder")
    vae_pct      = pct("vae_encode×3")
    unet_pct     = pct("unet_forward")
    backward_pct = pct("backward")

    print()
    print("  Hints:")

    if loader_pct > 30:
        print(
            f"  [!] DataLoader is {loader_pct:.0f}% of batch time."
            f" Try more workers (current: {num_workers}),"
            " pre-decode frames to .npy, or use a ramdisk / LMDB."
        )
    if transfer_pct > 10:
        print(
            f"  [!] Host→Device transfer is {transfer_pct:.0f}%."
            " Verify pin_memory=True and that workers finish before the GPU stalls."
        )
    if vae_pct > 25:
        print(
            f"  [!] VAE encode×3 is {vae_pct:.0f}%."
            " Pre-encode all frames to latents once and load from disk"
            " (saves 3× VAE passes per batch)."
        )
    if unet_pct > 50:
        print(
            f"  [!] UNet forward is {unet_pct:.0f}%."
            " Confirm AMP is active. Consider torch.compile(visual_editor,"
            " mode='reduce-overhead') for a free 10-20% speedup."
        )
    if encoder_pct > 20:
        print(
            f"  [!] Lips Encoder is {encoder_pct:.0f}%."
            " The mouth-crop CNN dominates; consider reducing MOUTH_CNN_BASE_CHANNELS"
            " or using a lighter backbone."
        )
    if backward_pct > 40:
        print(
            f"  [!] Backward pass is {backward_pct:.0f}%."
            " Gradient accumulation amortises the optimiser overhead over several batches."
        )

    balanced = loader_pct <= 20 and vae_pct <= 20 and unet_pct <= 55 and backward_pct <= 40
    if balanced:
        print("  [OK] No single stage dominates — pipeline looks balanced.")
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Profile the Stage 1 training pipeline.")
    parser.add_argument(
        "--name", required=True,
        help="Character name (data/characters/<name>)",
    )
    parser.add_argument(
        "--data-root",
        default=str(_ROOT / "data/characters"),
        help="Root directory for character data",
    )
    parser.add_argument("--batch-size",      type=int, default=4)
    parser.add_argument("--num-workers",     type=int, default=4)
    parser.add_argument(
        "--warmup-batches", type=int, default=3,
        help="Batches to discard before recording timings (default: 3)",
    )
    parser.add_argument(
        "--profile-batches", type=int, default=20,
        help="Batches to measure (default: 20)",
    )
    parser.add_argument(
        "--torch-profile", action="store_true",
        help="Export a chrome://tracing JSON via torch.profiler",
    )
    parser.add_argument(
        "--compile", action="store_true", default=False,
        help="Apply torch.compile (cudagraphs on Windows, inductor on Linux). Default: off.",
    )
    parser.add_argument(
        "--no-compile", dest="compile", action="store_false",
        help="Disable torch.compile (default)",
    )
    parser.add_argument(
        "--gradient-checkpointing", action="store_true",
        help="Enable gradient checkpointing on UNet (fewer activation bytes, ~30%% slower backward)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    profile_training_pipeline(
        character_name=args.name,
        data_root=Path(args.data_root),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        n_warmup_batches=args.warmup_batches,
        n_profile_batches=args.profile_batches,
        use_torch_profile=args.torch_profile,
        use_compile=args.compile,
        use_gradient_checkpointing=args.gradient_checkpointing,
    )


if __name__ == "__main__":
    main()
