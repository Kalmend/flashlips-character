# BUG-08: The masked loss terms differ from their stated weights and threshold

| | |
|---|---|
| **Type** | Bug (the README states "all weights implemented exactly") |
| **Found in** | [AUDIT.md](../../../research/AUDIT.md) §2 "Losses", §5 items 10 and 11 |
| **Affects** | The balance of Eq. 9's terms; when the lips term applies |
| **Depends on** | |
| **Related** | |
| **Estimate** | Half a day |
| **Status** | Done (2026-12-07) |

## Motivation

The README says the Stage 1 loss implements Eq. 9 with its weights exactly. Three things in `scripts/training/losses.py` and the configs differ from that:

1. **The masked pixel terms are three times the stated weight.** `l1_pixel_masked` and `l1_pixel_lips` sum the absolute error over three colour channels and divide by the mask's pixel count (`losses.py:377-381`, and the same for the lips term), which is three times a per-element mean.
2. **The lips threshold is checked on the batch, not per sample.** Eq. 6 applies the lips term when one sample's lips area is at least τ. The code compares τ with `lips_mask.sum()` over the whole batch (`losses.py:385-396`), so with a batch of 24 the term almost always applies, including to samples whose lips are barely visible.
3. **There are two values of τ:** 100 (`scripts/models/config.py:110`) and 200 (`scripts/data/config.py:81`).

**Example.** The pixel terms are weighted 10 and 100 against the perceptual terms' 50 and 5. At three times their stated weight they dominate the perceptual terms more than the paper intends, and L1 pulls toward the average mouth.

## What changes

1. Divide by the mask support times the channel count, so the terms are a per-element mean at their stated weight. (If the 3× was deliberate, write that down in the config and the README instead.)
2. Apply the lips term per sample, with an indicator per sample, and average over the samples where it applies.
3. One τ, in one config ([AGENTS.md](../../../../../AGENTS.md): constants have one home).

## Tests

- With a constant error of 1 inside the mask, each pixel term equals its weight.
- A batch with one sample above τ and one below applies the lips term to the first only.

## Done when

- [x] Both tests pass; one τ remains.

## What was done

- `scripts/training/losses.py`. In `forward` and `compute_cross_recon_losses`:
  - **Masked pixel terms:** `l1_pixel_masked` and `l1_pixel_lips` divide by the mask's support times the channel count (3). They are now a per-element mean at their stated weight, as the paper's MAE_w defines it (§3: Ω_w is the support after masking). Before, they were 3× their weight.
  - **Lips term per sample:** each sample's lips MAE_w counts when that sample's lips area is at least τ_lips. The term is the mean over the samples where it applies, and 0 when none does. It is computed without a Python branch on a GPU value, which also removes the device synchronisation DP-02 measured at `losses.py:388`.
- **One τ:** `VISUAL_EDITOR_CONFIG.LIPS_MASK_THRESHOLD = 200`, and `PIPELINE_CONFIG.MIN_LIPS_MASK_AREA` is removed. `MaskGenerator.create_lips_mask` and `manual_test_masks.py` read the one value.
  - 200 is the value `MaskGenerator` already applied to each sample: it returned an empty lips mask below it.
  - So training's effective threshold is unchanged, and this ticket's item 2 overstated the effect. Samples with barely visible lips already contributed nothing.
  - What changes is the weighting: a mean per sample instead of one mean over all the batch's lips pixels.
- Tests in `test_visual_editor.py`:
  - with an error of 1 inside the masks, each pixel term equals its weight, in self- and cross-reconstruction;
  - in a batch with one lips area above τ and one below, the term is the first sample's alone, and it is 0 with none above.
- Effect on training: the two pixel terms weigh a third of what they did against the perceptual terms.
- **The latent masked terms** had the same pattern: `l1_latent_masked` in both methods, and cross-reconstruction's `l1_latent` over the inverted mask. They summed over the 4 latent channels and divided by the mask's pixel count, so they were 4× their stated weight of 0.1.
  - **Decided (Oliver, 2026-12-07):** option (a), the same fix. "We have yet to find good working values for these anyway."
  - `losses.py`: one helper, `_l1_masked`, is the MAE_w of every masked term, latent and pixel: the absolute error inside the mask divided by the mask's support times the channel count. The latent terms are a per-element mean over the 4 latent channels at their stated 0.1, a quarter of their former effective weight.
  - Test in `test_visual_editor.py`: with a latent error of 1 everywhere, `l1_latent` and `l1_latent_masked` each equal their weight, in self- and cross-reconstruction.
  - With this, every weight of Eq. 9 is applied as stated, so the README's "all weights implemented exactly" holds.
- **Decided (Oliver, 2026-12-07):** accepted: τ = 200, and the shifted balance between the pixel and the perceptual terms.
