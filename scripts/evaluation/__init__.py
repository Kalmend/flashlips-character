"""
Evaluation harness: lip sync, mouth opening, seam colour, image quality and speed.

    python -m flash_lips.scripts.evaluation --help

Modules:
    score       the core: scores output frames against a held-out clip, whatever made them
    stage1      drives the editor from the held-out frames' own z_lips (no audio)
    audio_driven  the whole pipeline from audio, through inference/audio_to_video
    validation  Sync-C and mouth opening for the Stage 1 trainer's validation epochs
    clip        loads a held-out clip prepared by the preprocessing pipeline
    metrics     the metric functions (PSNR, SSIM, LPIPS, LMD, mouth opening, seam ΔE)
    syncnet     LSE-C / LSE-D, a port of syncnet_python
    landmarks   FAN 68-point landmarks (the LMD landmark model)
    media       video and audio files (PyAV)
    cli         the command line
"""
