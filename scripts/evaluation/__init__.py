"""
Evaluation harness: lip sync, mouth opening, seam colour, image quality and speed.

    python -m flash_lips.scripts.evaluation --help

Modules:
    score       the core: scores output frames against a held-out clip, whatever made them
    stage1      drives the editor from the held-out frames' own z_lips (no audio)
    audio_driven  the whole pipeline from audio, through inference/audio_to_video
    validation  the Stage 1 trainer's per-epoch sync check (Sync-C, the mouth's opening, shape and
                motion, its r with the reference), the check on saved checkpoints, and a sweep of
                gains on the driver's mouth
    gain        a gain on the driver's mouth (its blendshapes or z_lips) and how far it gets into z_lips
    crop_margin the jaw and lips against the bottom of the aligned crop
    clip        loads a held-out clip prepared by the preprocessing pipeline
    metrics     the metric functions (PSNR, SSIM, LPIPS, LMD, mouth opening, seam ΔE)
    syncnet     LSE-C / LSE-D, a port of syncnet_python
    landmarks   FAN 68-point landmarks (the LMD landmark model)
    media       video and audio files (PyAV)
    cli         the command line
"""
