# RS-02: Open-source real-time lip-sync for a known character, December 2026

| | |
|---|---|
| **Type** | Research (its output is [LANDSCAPE.md](../../LANDSCAPE.md)) |
| **Depends on** | |
| **Related** | [RS-01](../RS-01-paper-revisions-since-v3/README.md), [RS-03](../RS-03-audit-against-the-two-symptoms/README.md) |
| **Baseline** | The field as of December 2026 |
| **Estimate** | 1 day |
| **Status** | Done (2026-12-07): no open project meets the whole use case. Recommendation: keep flash-lips, benchmark ComplexSync and MuseTalk 1.5 against it, borrow colour harmonisation and sync supervision |

## Motivation

flash-lips exists because, in mid 2026, nothing open did real-time lip-sync of one fixed character well on consumer hardware. That may no longer be true. The single-character case is easier than the general one, and some methods are built for it (per-identity NeRF and Gaussian-splatting heads, per-identity fine-tuning of general editors). If a maintained project already does what we need, or uses a better method we can borrow, we should know before fixing this one.

**Example.** The use case is a streaming avatar: one character that moves, changes pose and appears in different scenes, driven by live speech (sometimes one voice, sometimes several speakers). It needs at least 25 fps end to end on an RTX 4090 or 5090 class GPU with low audio-to-video latency, a mouth that is as expressive as the speech, and no colour seam around the edited region.

## What is asked

1. The candidates, by family: mouth-region editors (inpainting or latent editing, GAN, diffusion, one-step), per-identity 3D heads (NeRF, 3D Gaussian splatting), audio-driven portrait animation, and streaming-avatar systems that wrap one of these.
2. For each serious candidate: repo, licence (and of its weights), last activity, reported speed and on what GPU, streaming or offline, whether it trains or fine-tunes on one identity, and known quality problems (colour seams, blurry teeth, muted mouth, jitter), from issues and papers.
3. Methods worth borrowing even where the project is not usable as a whole: colour-consistent compositing, keeping expressiveness, audio features, distillation to one step.
4. A shortlist of at most five, compared against the use case above, and a recommendation: which to try, and what that means for this codebase.

## Out of scope

- Closed or API-only products, except as a quality reference in one line.
- Running or installing any candidate.

## Done when

- [x] [LANDSCAPE.md](../../LANDSCAPE.md) covers the four items, each claim marked V, I or ?, with links.
- [x] Its first section is the shortlist and the recommendation.

## What was found

- **No open project meets the whole use case.** Each one misses at least one of these: editing the character's own video, streaming audio, 25 fps or more on a 4090/5090, training code for one identity, no colour seam.
- **Shortlist:** ComplexSync (a one-step latent mouth editor from November 2026; inference only, 16-frame windows), MuseTalk 1.5 (a proven real-time baseline with training code; users report the same VAE colour mismatch), Lip Forcing 1.3B (a causal streaming video-to-video editor; the 1.3B weights are not out), Ditto + Talk Like You (real time, weak teeth, fragile fine-tuning), SoulX-FlashHead Lite / LeapTalk (96 fps on a 4090, but it animates one still image).
- **Recommendation:** keep flash-lips. Benchmark ComplexSync and stock MuseTalk on held-out footage of the character to set a bar. For the colour seam, borrow LAB harmonisation (VidDub), identical relighting of input and target in training (X-Dub) and border-latent replacement (TBDub). For the muted mouth, borrow a cross-audio loss, a sync or lip-reading loss, and a random or perturbed reference, and pick checkpoints by a sync score. Replace Stage 2's mel + TCN with streaming HuBERT or wav2vec features, or NVIDIA Audio2Face-3D (ARKit-52 blendshapes, 453 fps on a 4090).
- **Ruled out for this use case:** per-identity NeRF and Gaussian heads (they assume a static camera and background) and image-to-video animators (they lose the character's own motion and scenes).
