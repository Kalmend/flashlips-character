# BUG-08: The pixel loss terms differ from their stated weights and threshold

| | |
|---|---|
| **Type** | Bug (the README states "all weights implemented exactly") |
| **Found in** | [AUDIT.md](../../../research/AUDIT.md) §2 "Losses", §5 items 10 and 11 |
| **Affects** | The balance of Eq. 9's terms; when the lips term applies |
| **Depends on** | |
| **Related** | |
| **Estimate** | Half a day |
| **Status** | Open |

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

- [ ] Both tests pass; one τ remains.
