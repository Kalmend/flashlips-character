# Research: what changed, and why the output fails

| | |
|---|---|
| **Baseline** | `main` @ `ef8f068` (2026-06-16) |
| **Status** | Done (2026-12-13): RS-07 to RS-09 (LipsChange's purpose, our LipsChange's lost motion, the PAPER.md addendum checked) done. RS-01 to RS-05 done 2026-12-07; RS-06 (the hole's shape, for EX-28) done 2026-12-12. The audit's bugs are tickets in [bugs](../bugs/README.md), first; the ideas to try are tickets in [experiments](../experiments/README.md) |
| **Documents** | [PAPER.md](PAPER.md) (RS-01), [LANDSCAPE.md](LANDSCAPE.md) (RS-02), [AUDIT.md](AUDIT.md) (RS-03), [DATASET.md](DATASET.md) (RS-04), [COHESION.md](COHESION.md) (RS-05), [DECISIONS.md](DECISIONS.md) (Oliver's decisions, which win over the research) |
| **Owner** | Oliver |

## Summary

The implementation follows FlashLips v3 (arXiv:2512.20033v3, April 2026) with deliberate changes for a single character: MediaPipe blendshapes instead of the EmoPortraits backbone, pre-computed SDXL VAE latents, a causal TCN over mel features instead of the paper's transformer over wav2vec, and cross-reconstruction training. Training ran on RunPod. The results had two faults:

1. **Lost expressiveness.** The mouth opens and shapes less than the audio, or the source frame, asks for.
2. **Colour mismatch.** The generated region does not match the colour of the face around it.

Six months on, three things may have changed: the paper (new versions, an official code release), the field (new open-source real-time lip-sync, especially for one known identity), and the models available to read the code. This epic gathers the facts before any code changes.

## Questions this epic answers

- Has the paper changed since v3, and does any change touch what this code relies on (losses, the lips encoder, the self-refinement stage, compositing, colour handling)? Is there official code or weights?
- Is there an open-source project that already does real-time lip-sync of one predefined character better, or a method worth borrowing?
- Are the two symptoms caused by bugs in this code, by its deviations from the paper, or by the design itself?

The answers lead to one decision: **fix this design, change parts of it, or replace it.** That decision is Oliver's and is made after the three tickets report.

## Tickets

| Ticket | What | Depends on | Status |
|---|---|---|---|
| [RS-01](tickets/RS-01-paper-revisions-since-v3/README.md) | The paper since v3: new versions, official code, follow-up work | | Done: no new version, no code; two disagreements with the code on z_lips and ColorJitter |
| [RS-02](tickets/RS-02-open-source-landscape/README.md) | Open-source real-time lip-sync for a known character, December 2026 | | Done: nothing open meets the whole use case; keep flash-lips, benchmark ComplexSync and MuseTalk, borrow colour and sync fixes |
| [RS-03](tickets/RS-03-audit-against-the-two-symptoms/README.md) | Audit of this code against the paper and the two symptoms | [SU-01](../setup/tickets/SU-01-a-fresh-checkout-runs-its-tests/README.md) | Done: mainly bugs and mismatches between training and inference (EMA BatchNorm, mouth crop, latent flip), then the ColorJitter scope; the VAE is ruled out |
| [RS-04](tickets/RS-04-a-training-dataset-with-a-quality-bar/README.md) | A training dataset for one character, with a quality bar (the earlier footage is lost) | | Done: the Obama weekly addresses (17 h, public domain, research use only), measured on the AD-NeRF `Obama` clip against published Wav2Lip and RAD-NeRF numbers; May as a second benchmark |
| [RS-05](tickets/RS-05-a-cohesive-face-without-a-muted-mouth/README.md) | A cohesive face without a muted mouth: how other editors supervise the mouth's shape and the face's appearance, and stop the reference supplying the mouth | | Done: no published editor mixes targets within a sample; first try B's mouth out of the reference, then a shape-only mouth on cross samples (VidDub) |
| [RS-06](tickets/RS-06-the-hole-s-shape/README.md) | The hole's shape: the published half-moons, how LatentSync anchors its mask, the evidence on shape and size, and the published holes in this project's crop | | Done: LatentSync uses a notched mask (`mask.png`); the half-moon is an unused file with the worst sync of its ablation; no paper compares shapes at the same area; in this crop the chin is below the edge, so a jaw-containing half-moon is arm D's rectangle. Input for [EX-28](../experiments/tickets/EX-28-the-hole-s-shape/README.md) |
| [RS-07](tickets/RS-07-what-lipschange-is-for/README.md) | What LipsChange is for in the paper, what its numbers show it changes, and whether the case holds for one character | | Done (2026-12-13): for running mask-free, not for motion; the paper's own table shows cross-audio sync equal or a little lower with it. Only its appearance half holds for one character with a fixed hole |
| [RS-08](tickets/RS-08-why-our-lipschange-moves-the-mouth-less/README.md) | Why our LipsChange moves the mouth less and leaks more, and the variants a single-character LipsChange could try | | Done (2026-12-13): its targets are its base's output, and it copies the mouth it sees; motion falls at once and recovers only partly. One test proposed: real pairs from the character's own footage |
| [RS-09](tickets/RS-09-paper-md-s-addendum-checked/README.md) | PAPER.md's addendum (the training stages, the distillation) checked claim by claim against v3, and the differences no ticket covers | | Done (2026-12-13): 39 of 49 claims confirmed, 7 wrong (corrected in PAPER.md), 3 not checkable; four uncovered differences now in DECISIONS.md |
