# EX-18: Self-reconstruction, cross-reconstruction and alternating, compared

| | |
|---|---|
| **Type** | Experiment (the existing strategies compared once their bugs are fixed; no new strategy) |
| **Category** | Training recipe |
| **Source** | README (cross-reconstruction and alternating are this repo's improvements); [AUDIT.md](../../../research/AUDIT.md) §3 E3 and §4 C3 |
| **Depends on** | [BUG-06](../../../bugs/tickets/BUG-06-the-alternating-strategy-ignores-its-config/README.md) (each strategy must do what it says before it is compared), [EX-02](../EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md) |
| **Related** | [EX-19](../EX-19-a-seamless-face-without-a-muted-mouth/README.md) (the targets of a cross sample, tested on their own), [EX-10](../EX-10-the-reference-must-not-supply-the-mouth/README.md) (the same worry, the reference's mouth, handled another way), [D1](../../../research/DECISIONS.md#d1-a-deviation-from-the-paper-is-not-a-defect-until-an-experiment-shows-it-is-worse) |
| **Estimate** | 1 day, plus a Stage 1 run per strategy |
| **Status** | Proposed (2026-12-07) |

## Motivation

The paper trains Stage 1 by self-reconstruction only. This repo added cross-reconstruction (z_lips from frame A painted onto frame B, the mouth judged against A and the rest against B) and an alternating strategy, to stop a single-character editor from copying the reference's mouth (README). They are deliberate improvements and stay available unless shown worse ([D1](../../../research/DECISIONS.md#d1-a-deviation-from-the-paper-is-not-a-defect-until-an-experiment-shows-it-is-worse)). They have never been compared fairly: the alternating strategy ignores its own config ([BUG-06](../../../bugs/tickets/BUG-06-the-alternating-strategy-ignores-its-config/README.md)). How a cross sample is judged, the whole image against frame B, is a separate question with its own experiment ([EX-19](../EX-19-a-seamless-face-without-a-muted-mouth/README.md)); this one runs the cross strategy with the incumbent loss, or with EX-19's winner if that is done first.

**Example.** The default config (`base.yaml`) trains with `self_recon`; `exp_c` trained with the others. If the first attempt's muted mouth came from the `exp_c` runs, it may have been that bug or the cross sample's targets (EX-19), not the strategies themselves.

## What to try

Three Stage 1 runs on the same data, steps and seed, with the bugs fixed: self-reconstruction only, cross-reconstruction, alternating. The cross-only arm needs a small change first: `create_strategy` accepts only `self_recon` and `alternating` (`training_strategy.py:480-484`), so `CrossReconStrategy` runs today only as half of `alternating`. For the self-reconstruction arm, the literature's default form is a reference that cannot supply the mouth plus a shape term ([COHESION.md](../../../research/COHESION.md) §1.3, with EX-10 and EX-11).

## How to measure

EX-01's mouth-opening ratio, Sync-C and seam ΔE; EX-10's reference-shortcut measure (the reason cross-reconstruction exists).

## Out of scope

- New strategies.

## Done when

- [ ] The three strategies against each other on the metrics above.
- [ ] The outcome recorded here. A strategy is removed only if it is shown worse on these metrics.
