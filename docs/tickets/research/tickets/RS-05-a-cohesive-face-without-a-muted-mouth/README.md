# RS-05: A cohesive face without a muted mouth: how other editors supervise the mouth

| | |
|---|---|
| **Type** | Research (its output is [COHESION.md](../../COHESION.md)) |
| **Depends on** | |
| **Related** | [EX-19](../../../experiments/tickets/EX-19-a-seamless-face-without-a-muted-mouth/README.md) and its [visual](../../../experiments/tickets/EX-19-a-seamless-face-without-a-muted-mouth/visual.html), [D3](../../DECISIONS.md#d3-the-whole-image-perceptual-term-in-cross-reconstruction-is-deliberate-and-undecided), [EX-18](../../../experiments/tickets/EX-18-self-reconstruction-against-cross-reconstruction/README.md), [EX-10](../../../experiments/tickets/EX-10-the-reference-must-not-supply-the-mouth/README.md), [EX-04](../../../experiments/tickets/EX-04-lab-colour-harmonisation-after-decoding/README.md), [EX-07](../../../experiments/tickets/EX-07-compositing-where-the-seam-sits/README.md), [EX-11](../../../experiments/tickets/EX-11-a-sync-or-lip-reading-loss/README.md), [LANDSCAPE.md](../../LANDSCAPE.md) §7 |
| **Baseline** | `main` @ `ef8f068` |
| **Estimate** | Half a day |
| **Status** | Done (2026-12-07), Opus subagent |

## Motivation

Training the editor on one character pulls between two failures. Cross-reconstruction judges the blanked lower face against frame A (whose mouth z_lips carries) and the whole image against frame B (whose face is rebuilt). Judged that way the face is cohesive, but the mouth is pulled toward B and comes out muted. Judging the region against A alone opens the mouth, but paints the region in A's pose and lighting, and a seam shows. Self-reconstruction avoids the conflict, because both targets are the same frame, but in January 2026 the editor then ignored z_lips. This was one of the main reasons the project stopped ([D3](../../DECISIONS.md#d3-the-whole-image-perceptual-term-in-cross-reconstruction-is-deliberate-and-undecided)).

**Example.** Wav2Lip, MuseTalk and LatentSync also blank the lower face and fill it, and their outputs do not show a seam at the edge of the blanked region. How do they get the mouth's shape from one source and the face's appearance from another, and stop the model copying the mouth from the reference? EX-19 lists five candidates (near pairs, a colour-matched target, a gradient-domain loss, a shape-only loss, self-reconstruction alone). This ticket checks them against the literature and finds what is missing.

## What is asked

1. **How published mouth editors are trained**, one row each, for those that blank a region and fill it (at least: Wav2Lip, VideoReTalking, DINet, IP_LAP, StyleSync, Diff2Lip, MuseTalk 1.5, LatentSync 1.6, KeySync, OmniSync, FlashLips itself, and the 2026 ones in [LANDSCAPE.md](../../LANDSCAPE.md)):
   - what is blanked, and how big;
   - what the reference is (same video or not, how it is picked, whether its mouth is hidden or perturbed);
   - what each loss compares with what, and over which region;
   - whether any sample has different frames for the mouth and the face;
   - how the output is put back into the frame (paste-back, feathering, colour correction).
2. **How each one stops the model copying the reference's mouth**, the reason this repo added cross-reconstruction. Which of those work for one character with no other identities?
3. **How each one avoids a seam or a colour step** at the edge of the blanked region: in the training targets, in the loss (gradient-domain, perceptual, adversarial on the seam), or at compositing.
4. **Supervising the mouth's shape apart from its appearance:**
   - losses on lip landmarks, blendshapes, an encoder's latent (cycle consistency), lip-reading or sync experts;
   - pseudo ground truth built by warping or colour transfer;
   - whether any shows more mouth motion than a pixel loss.
5. **Evidence on the muted mouth itself:** papers that measure mouth amplitude or "regression to the mean" in lip-sync editors, and what fixed it.
6. **A ranked list for EX-19.** For each candidate: what it needs (code, a model, data), its expected effect on mouth motion and on the seam, its risk, and whether it fits the real-time budget (it is training-only, or it adds cost at inference). Mark which candidates EX-19 already has and which are new.

## Out of scope

- Changing code. Training anything. Downloading datasets or weights.
- Replacing the editor architecture (RS-02 covered that).

## Done when

- [x] [COHESION.md](../../COHESION.md) covers the six items, each claim marked V, I or ?, with links.
- [x] Its first section is the ranked list for EX-19.

## What was found

Details, sources and the per-editor table are in [COHESION.md](../../COHESION.md). EX-19 and its visual are updated to match.

- **No published editor judges one sample's regions against different frames.** RS-05 read 20 editors: GAN, diffusion and 2026 ones, plus FlashLips v3. Where the mouth and the face must come from different sources:
  - most keep one real frame as the target and put the mismatch on the input side (X-Dub, TBDub, LiveSync, FlashLips' synthetic-to-real pairs);
  - one drops the mouth's reconstruction loss on those samples and judges the mouth by sync only (VidDub).
- **The motivation's example was wrong.** Wav2Lip, MuseTalk and LatentSync never face the A/B conflict. They fix the seam at paste-back, and users still report seams for Wav2Lip and MuseTalk.
- **B's mouth is pulled on three ways:**
  - the perceptual terms;
  - the reference, which is B with its mouth visible (ADR-002's January fix had masked it);
  - possibly the hole's outline, drawn from B's own jaw.
- **The ranked list** for EX-19:
  1. B's mouth out of the reference;
  2. shape-only judging of the mouth on cross samples;
  3. self-reconstruction with a reference that cannot supply the mouth (EX-18);
  4. a hole that does not follow B's jaw;
  5. near or matched pairs;
  6. region split with harmonisation at compositing;
  7. a colour-matched target fitted on skin;
  8. a discriminator;
  9. a gradient-domain loss.
- **Found in the code** (confirmed by the main session):
  - [BUG-19](../../../bugs/tickets/BUG-19-dataloader-workers-draw-the-same-references-and-flips/README.md): every DataLoader worker draws the same references and flips;
  - BUG-03 also hits cross samples;
  - three comments cite an "ADR-006" that does not exist (added to BUG-15);
  - there is no cross-only strategy name (noted in EX-18).
