# BUG-03: The flip augmentation is wrong for pre-computed latents and for blendshapes

| | |
|---|---|
| **Type** | Bug (an equivariance the code assumes and that does not hold) |
| **Found in** | [AUDIT.md](../../../research/AUDIT.md) §1, §3 E2 and E11, §4 C2 (experiments E02, E04) |
| **Affects** | Both symptoms, whenever pre-computed latents are used (README step 3) |
| **Depends on** | |
| **Related** | [EX-06](../../../experiments/tickets/EX-06-colour-augmentation-of-the-whole-stage-1-sample/README.md) (also needs pixel-space augmentation of latents) |
| **Estimate** | 1 day |
| **Status** | Open |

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
