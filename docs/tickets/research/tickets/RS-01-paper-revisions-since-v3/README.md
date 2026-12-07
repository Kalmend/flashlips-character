# RS-01: The paper since v3: new versions, official code, follow-up work

| | |
|---|---|
| **Type** | Research (its output is [PAPER.md](../../PAPER.md)) |
| **Depends on** | |
| **Related** | [RS-02](../RS-02-open-source-landscape/README.md), [RS-03](../RS-03-audit-against-the-two-symptoms/README.md) |
| **Baseline** | arXiv:2512.20033v3 (April 2026), the version the code was built against |
| **Estimate** | Half a day |
| **Status** | Done (2026-12-07): no version after v3 and no official code. v3 disagrees with the code on the lips vector (12-D concatenated, not 32-D summed) and on the scope of ColorJitter; both were passed to RS-03 |

## Motivation

The code cites v3 of the paper by section and equation: the Eq. 9 loss weights, the Table A.1 U-Net, the 52-channel editor input of §A.3, the ColorJitter values of §A.1, the self-refinement pairs of §3.1.2 and §A.2. If a later version changed any of these, or added a step this code never had, the code may be faithful to a design the authors themselves moved away from.

**Example.** If v4 added a colour-correction or blending step at paste-back, or a new loss on the mouth region's colour, our colour-mismatch symptom may be the cost of following v3.

## What is asked

1. Every version of arXiv:2512.20033 after v3: date, and what changed (read the comments field and the text; diff v3 against the latest).
2. For each change, whether it touches something this code relies on (the list above), and what it would mean here.
3. Anything the paper (latest version) says about how the edited face is put back into the frame, colour consistency, and keeping the mouth expressive; quote it with its section.
4. Venue (accepted where?), project page, official code, weights, and their licences.
5. Follow-up work by the same authors, or papers that cite FlashLips and improve on it, up to December 2026.

## Out of scope

- Changing code. Reading this repository beyond what is needed to name what it relies on.
- Other lip-sync methods in general: [RS-02](../RS-02-open-source-landscape/README.md).

## Done when

- [x] [PAPER.md](../../PAPER.md) answers the five items, each claim marked V, I or ?, with links.
- [x] Its first section is a short summary: does anything found change what we should build?

## What was found

- **No new version.** v3 (2026-04-19) is the latest on arXiv; v4 does not exist. The paper was published at CVPR 2026 (pp. 10898–10908), and the published text, equations, weights and tables match v3. The project page still says "Code coming soon"; there are no weights.
- **Two places where v3 disagrees with the code**, both relevant to the symptoms: z_lips is 12-D (8-D expression part and 4-D mouth-crop residual, concatenated), where the code sums two 32-D vectors; and ColorJitter is applied "for Stage 1", not explicitly limited to the lips-encoder input. Table 5 reports that a larger mouth-crop part improves lip-sync but leaks appearance.
- **The paper says nothing about compositing**, VAE precision or resolution. It has no loss aimed at how far the mouth moves.
- **Follow-up work is thin.** The first author's thesis calls the SDXL VAE "a core limitation". PVSync (October 2026) scores lip articulation phoneme by phoneme, which could measure the muted-mouth symptom; its code is not released.
