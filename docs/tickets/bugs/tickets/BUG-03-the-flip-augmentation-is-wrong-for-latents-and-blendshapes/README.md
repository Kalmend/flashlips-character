# BUG-03: The flip augmentation is wrong for pre-computed latents and for blendshapes

| | |
|---|---|
| **Type** | Bug (an equivariance the code assumes and that does not hold) |
| **Found in** | [AUDIT.md](../../../research/AUDIT.md) §1, §3 E2 and E11, §4 C2 (experiments E02, E04) |
| **Affects** | Both symptoms, whenever pre-computed latents are used (README step 3) |
| **Depends on** | |
| **Related** | [EX-06](../../../experiments/tickets/EX-06-colour-augmentation-of-the-whole-stage-1-sample/README.md) (also needs pixel-space augmentation of latents) |
| **Estimate** | 1 day |
| **Status** | Blocked (2026-12-07): the `precompute_latents.py` change is a patch for the main session to apply |

## Motivation

The dataset flips half the samples horizontally (paper §A.1). When pre-computed latents exist, it flips the **latents** along their width instead of encoding the flipped image (`scripts/data/visual_editor_dataset.py:232-246`). The comment there states the assumption: "The SDXL VAE is fully-convolutional, so flip_h(encode(x)) == encode(flip_h(x))." That is false: a convolution is only mirror-equivariant if its kernels are mirror-symmetric, and the VAE's are not. So in half the samples the latent targets and inputs no longer match the pixel targets, and the editor is trained toward two different answers at once. Pre-computing latents is a deliberate optimisation (README); only the flip is wrong.

The same flip also leaves the blendshapes unswapped (`visual_editor_dataset.py:228`): `mouthLeft` stays `mouthLeft` on a mirrored face. The audit measured this one as small (E04: 0.028 unswapped against 0.021 swapped, near MediaPipe's own noise).

**Example.** E02: decoding a latent-flipped latent gives 25.6 dB PSNR against the flipped image, against 38.2 dB for encoding the flipped image; the colour error rises from ΔE 1.4 to 4.8, with colour fringes.

**Cross samples too** ([COHESION.md](../../../research/COHESION.md) §7). A cross sample re-encodes its input from pixels (`training_strategy.py:361-362`), but its target outside the hole and its reference latent come from the flipped pre-computed latents (`visual_editor_dataset.py:239-243`). On a flipped cross sample, the editor is trained to change pixels outside the hole that were correct.

## What changes

1. Pre-compute latents for the flipped frames too (twice the storage), and pick the stored flipped latent when the flip fires. The other option, flipping in pixel space and encoding on the fly, gives up the 32% speed-up the pre-computation exists for.
2. On a flip, swap the left/right pairs of blendshapes (`mouthLeft`/`mouthRight`, `mouthSmileLeft`/`Right`, and every `*Left`/`*Right` pair).
3. The comment states what the code does, not the false equivalence.

## Tests

- For a random image, the latent used for a flipped sample decodes to the flipped image at the same PSNR as an unflipped one (within 1 dB).
- On a flip, each `*Left` blendshape takes the `*Right` value and the reverse.

## Done when

- [ ] Both tests pass; the pre-compute step writes the flipped latents.
- [ ] If the old training volume still exists: whether `data/<character>/latents/` existed there, which says whether the first attempt ran with this bug.

## What was done

- `scripts/data/config.py`: `FileNames` names the four latent files (`LATENTS_FILE`, `LATENTS_MASKED_FILE`, `LATENTS_FLIPPED_FILE`, `LATENTS_MASKED_FLIPPED_FILE`) and `BLENDSHAPE_NAMES_FILE`.
- `scripts/data/visual_editor_dataset.py`:
  - A flipped sample reads its four latents from the files of the flipped frames.
  - A partial set of latent files raises `FileNotFoundError` and names the `precompute_latents --overwrite` command. An old two-file set is refused, not silently used.
  - On a flip, every `*Left` blendshape swaps with its `*Right` partner (`blendshape_flip_order`, by name from `landmarks/blendshapes_names.json`, which is required). An unpaired side raises.
  - The false equivariance comment is gone.
  - Every stored latent is now the latent of the image it stands for, so `z_reference_masked_exact` and `encode_where_inexact` are removed (`training_strategy.py`, `stage1_trainer.py`).
- `scripts/tools/make_synthetic_character.py` writes `blendshapes_names.json` with MediaPipe's 52 names (`MEDIAPIPE_BLENDSHAPE_NAMES`, checked against a real `extract_blendshapes` output).
- `scripts/preprocessing/precompute_latents.py` is outside this work's files. Its change is a patch that also adds `scripts/tests/test_precompute_latents.py`. The patch writes the two flipped files, encoding `flip(frame)` and `flip(frame * (1 - mask))`, and skips only when all four files exist. Its tests pass against the patched module (3).
- Tests:
  - `test_stage1_trainer.py::TestDatasetLatentsAndFlip` (6): each sample gets the stored latents of its own, possibly flipped, images; missing flipped files raise; a flip swaps the left and right blendshapes; missing names raise; an unpaired side raises; the collated batch carries the latents.
  - `test_paper_alignment_track_b.py`: `test_flip_does_not_change_blendshapes` asserted the opposite of this ticket and passed only because its blendshapes were zero. It is replaced by `test_flip_swaps_only_the_left_right_blendshapes`.
  - `test_precompute_latents.py` (in the patch): a stand-in encoder that is not mirror-equivariant shows the flipped files hold `encode(flip(x))` and `encode(flip(x * (1 - mask)))`; an incomplete set is completed without `--overwrite`; with the real SDXL VAE, a flipped sample's stored latents decode to its images within 1 dB of an unflipped sample's.
- Measured with the SDXL VAE on the GPU, on the latent a flipped sample is trained on:

  | Images | Relative error before | Relative error after | PSNR before | PSNR after | PSNR unflipped |
  |---|---|---|---|---|---|
  | 6 real faces (E01's set) | 0.75 | 1.8e-4 | 25.6 dB | 38.2 dB | 38.2 dB |
  | Synthetic frames | 0.88 | 1.7e-4 | 24.6 dB | 33.8 dB | 34.3 dB |
  | Synthetic frames, mouth zeroed | 0.65 | 1.8e-4 | 23.4 dB | 33.5 dB | 34.3 dB |

  - Relative error is mean |z_used − encode(flip x)| / mean |encode(flip x)|.
  - "Before" is the flipped stored latent. "After" is the stored fp16 latent of the flipped image; its residual error is fp16 rounding.
- To finish:
  - The main session applies the patch.
  - Each host re-runs `precompute_latents --name <character> --overwrite`. The dataset refuses the old two-file sets until then.
  - The old-volume check is open: it needs the old training volume.
