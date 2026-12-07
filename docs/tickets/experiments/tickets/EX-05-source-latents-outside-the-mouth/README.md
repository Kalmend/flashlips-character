# EX-05: Source latents outside the mouth before decoding

| | |
|---|---|
| **Type** | Experiment (inference only; no retraining) |
| **Category** | Colour seam |
| **Source** | [LANDSCAPE.md](../../../research/LANDSCAPE.md) §1 item 3, §7.1 items 2 and 4 (TBDub's border-latent replacement, UniSync's latent injection) |
| **Depends on** | [EX-02](../EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md), [EX-01](../EX-01-an-evaluation-harness/README.md) |
| **Related** | [EX-04](../EX-04-lab-colour-harmonisation-after-decoding/README.md), [AUDIT.md](../../../research/AUDIT.md) §4 C4 (weak supervision just outside the mask) |
| **Estimate** | 1 day |
| **Status** | Proposed (2026-12-07) |

## Motivation

The editor predicts a residual over the whole latent: the output is `VAE_decoder(z_masked + Δz)` (`scripts/models/visual_editor.py`). Outside the mouth nothing should change, but the residual is free to drift there, and the audit found the loss supervises the band just outside the mask only weakly ([AUDIT.md](../../../research/AUDIT.md) §4 C4). Two 2026 editors fix this in latent space: they overwrite every latent cell outside the mouth with the source's own latents before decoding, so the decoder sees original skin right up to the edit.

**Example.** TBDub replaces the outer ring of latent cells with the source latents before decoding. UniSync overwrites all non-mouth latents with the source's, then blends in pixel space with a dilated, blurred mask.

## What to try

1. Encode the unmasked source frame (already done for the reference path; pre-computed latents exist for training frames).
2. Before decoding, replace the latents outside a dilated mouth mask (downsampled to the 32×32 latent grid) with the source's latents. Variants: a hard replacement; a soft blend with a blurred latent mask; replacing only an outer ring (TBDub).
3. Decode and compare against the plain output.

## How to measure

EX-01's seam ΔE and LPIPS on the region outside the mouth, and mouth opening (the replacement must not shrink the mouth: at 256 px the mouth covers only a few latent cells, so the mask dilation matters).

## Out of scope

- Retraining the editor with latent injection.

## Done when

- [ ] Seam ΔE, LPIPS outside the mouth and mouth opening for each variant, against the plain output.
- [ ] A decision on which variant, if any, to adopt, and whether it combines with EX-04.
