# RS-07: What LipsChange is for, and whether it is for one character

| | |
|---|---|
| **Type** | Research |
| **Depends on** | |
| **Related** | [BUG-21](../../../bugs/tickets/BUG-21-lipschange-cannot-train-on-today-s-stage-1/README.md) (the rehearsal on Union hole #1, EMA 29), [EX-02](../../../experiments/tickets/EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md) (the first LipsChange run), [RS-08](../RS-08-why-our-lipschange-moves-the-mouth-less/README.md) (our implementation), [PAPER.md](../../PAPER.md) §4.4 and its addendum, [RECIPE.md](../../../RECIPE.md) (the LipsChange row) |
| **Baseline** | `dev` @ `da37653` |
| **Estimate** | Half a day |
| **Status** | In progress (2026-12-13): Opus subagent |

## Motivation

Oliver (2026-12-13), on the rehearsal's result: "If LipsChange's goal was to bridge the gap from self-driven to cross-driven in original paper, maybe it doesnt make sense for us. Or at least it should improve the cross driven sync scores and motion. The colour win is very little in my book. Or perhaps our lipschange should differ in some way because we have a single character."

The rehearsal ([BUG-21](../../../bugs/tickets/BUG-21-lipschange-cannot-train-on-today-s-stage-1/README.md)): LipsChange fine-tuned from Union hole #1, EMA epoch 29 (a masked Stage 1 editor, the paper's R_φ) for 10 epochs. On the selection clip, cross-driven:

| | Union hole #1, EMA 29 | LipsChange |
|---|---|---|
| Lip colour ΔE | 3.59 | 1.44 |
| Seam ΔE inside the hole | 2.95 | 1.69 |
| Sync-C (the real footage: 7.95) | 6.34 | 6.08 |
| Spread ratio (1 = the driver's range of opening) | 0.822 | 0.781 |
| Closures made, of the driver's (MediaPipe) | 0.83 | 0.63 |
| Leak: r with the edited frame's mouth (lower better) | 0.148 | 0.181 |

The first LipsChange run ([EX-02](../../../experiments/tickets/EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md), Step 2) was no better cross-driven than its base either.

## What is asked

1. **The purpose the paper gives LipsChange**, quoted with its section (FlashLips, arXiv:2512.20033v3: §1, §3.1.2, §4, Appendix A.2 and C, and the CVPR copy if it differs). Is it to bridge self-driven and cross-driven, to remove the mask at inference, to fix appearance and stability, or something else?
2. **What the paper's numbers show it changes**: every table or figure that compares the mask-free LipsChange model with the masked reconstruction model, or with/without the self-refinement stage. Each metric, self- and cross-audio: sync (LSE-C/D or the like), FID/FVD, identity, the mouth's motion or expressiveness. Which improve, which do not, by how much. If no row separates them, say so.
3. **How the paper builds its pseudo-pairs**: the two directions and their shares, where the pair's lips vector comes from (v3 says lips poses can be borrowed across identities), and whether anything else in the paper depends on having many identities.
4. **Comparable schemes elsewhere**: published lip-sync or talking-face editors that train a mask-free (or unmasked-input) model on pairs their own masked model makes, or that use self-refinement, cycle or synthetic-pair training. What each reports the scheme fixes, especially sync and motion, and whether any works on one identity.
5. **Oliver's questions, answered plainly**, each with its evidence and a mark (below):
   - (a) Was LipsChange's goal to bridge the gap between self-driven and cross-driven?
   - (b) By the paper's evidence, should it improve cross-driven sync and motion?
   - (c) Does the case for it hold for one character, with a fixed hole (our editors use a fixed mask whose shape does not depend on the mouth, [EX-22](../../../experiments/tickets/EX-22-the-mask-must-not-tell-the-mouth/README.md)), or what in that setting changes it?
6. **What a single-character LipsChange could do differently**, as far as the paper and the literature suggest. RS-08 covers our code; here, only what the sources support.

## Out of scope

Training, running models, changing code. Our implementation beyond what point 3 needs to compare.

## How to read this

- **V**: verified in the source (the paper's text, table or figure, or a repo at a linked commit), with the section, table or line. **I**: inferred; the basis is given. **?**: not found or not published.
- The arXiv HTML extracts some maths with doubled characters ("11 million" for 1M, "KK" for K): read numbers in the tables and figures, or in the PDF.

## Done when

- [ ] The paper's stated purpose, quoted (1), and every comparison it reports, with numbers (2).
- [ ] The pseudo-pairs and their dependence on many identities (3).
- [ ] Comparable schemes, with what each reports (4).
- [ ] Oliver's three questions answered (5), and what the sources suggest for one character (6).

## What was found
