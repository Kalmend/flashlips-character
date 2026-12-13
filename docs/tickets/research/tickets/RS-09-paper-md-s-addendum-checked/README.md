# RS-09: PAPER.md's addendum checked against v3

| | |
|---|---|
| **Type** | Research |
| **Depends on** | |
| **Related** | [PAPER.md](../../PAPER.md) ("Addendum (2026-12-13): the training stages and the distillation"), [EX-31](../../../experiments/tickets/EX-31-the-distilled-lips-encoder/README.md), [EX-12](../../../experiments/tickets/EX-12-pretrained-streaming-speech-features/README.md), [EX-13](../../../experiments/tickets/EX-13-stage-2-conditioning-from-v3/README.md), [DECISIONS.md](../../DECISIONS.md) |
| **Baseline** | `dev` @ `da37653` |
| **Estimate** | Two hours |
| **Status** | In progress (2026-12-13): Opus subagent |

## Motivation

The addendum was written from a quick read of v3's HTML. Oliver's note on it (2026-12-13): "The following is a quick read of the paper and every claim must be verified and double checked. We have already decided on multiple purposeful diversions and those are clearly marked as such in decisions. Our model is a single-character version of what the paper produces."

## What is asked

1. **Every factual claim of the addendum** (its stages table, the caution on the HTML, points 1-7 and "What it means for us") checked against FlashLips v3 (arXiv:2512.20033v3), in the PDF or the HTML's tables and figures. For each: confirmed, wrong (with the correct reading and where it is), or not checkable. Claims of absence ("the paper does not say ...") are checked by searching the whole paper, appendix included.
2. **The claims about this repository** in "What it means for us" checked against the tickets and the code: the distilled encoder parked in EX-31, "about 14k steps against 200k" for Stage 1.5, and the Stage 2 gaps said to be in EX-12 and EX-13.
3. **Anything the addendum says that a ticket or [DECISIONS.md](../../DECISIONS.md) does not cover**: a difference between v3 and this code that no ticket, decision or RECIPE row records. List each with where v3 says it and where our code does otherwise.

## Out of scope

Training, running models, changing code, editing PAPER.md (this ticket reports; the main session corrects PAPER.md from it).

## How to read this

- **V**: verified in the source (section, table, figure or line). **I**: inferred; the basis is given. **?**: not checkable.
- The arXiv HTML extracts some maths with doubled characters ("11 million" for 1M, "88D" for 8D): read numbers in the tables and figures, or in the PDF.

## Done when

- [ ] Every claim of the addendum marked, with the correct reading where it is wrong (1).
- [ ] The repository claims checked (2).
- [ ] The differences no ticket or decision covers, listed (3).

## What was found
