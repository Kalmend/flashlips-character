# Decisions

Oliver's decisions on the research. Where they differ from [PAPER.md](PAPER.md), [LANDSCAPE.md](LANDSCAPE.md) or [AUDIT.md](AUDIT.md), this file wins.

## D1: A deviation from the paper is not a defect until an experiment shows it is worse

Decided by Oliver, 2026-12-07.

Several parts of this code differ from FlashLips v3 on purpose: they are attempts at improvements, or use different models suited to one character. Such a deviation is a hypothesis, not a fault. It stays the default until an experiment, measured on the same data and budget, shows the paper's version (or another alternative) is better. "The paper does it differently" is never enough on its own.

What this means for the tickets:

- An experiment that touches a deviation compares the repo's choice (the incumbent) against the alternative. The incumbent stays unless the alternative wins on the experiment's metrics without losing on the others (speed included: this is a real-time system).
- The research documents list deviations among the "causes" of the two symptoms. Read those as hypotheses to test, not findings.
- A **bug against the code's own intent** is different: code that does not do what its own comments, README or config say it does. Those are defects whatever the paper says, and they are fixed without an experiment.

### The deviations, classified

From the README ("Why I built this", the comparison tables), the audit ([AUDIT.md](AUDIT.md) §2) and the old design records in `docs/old-stale-docs/design_decisions/`, deleted after commit 29519cd. Rows marked "unconfirmed" follow [D4](#d4-additions-whose-purpose-is-not-recorded-are-incumbents-too).

| Deviation | Class | Basis | Tested by |
|---|---|---|---|
| MediaPipe 52 blendshapes and an MLP instead of the frozen EmoPortraits backbone | Intentional | README: identity-invariant by construction, no neural backbone on the GPU | (none proposed) |
| Pre-computed VAE latents | Intentional | README: removed about 32% of batch time. The latent-space flip that came with it is a bug (below) | |
| A curated reference pool | Intentional | README: "Single-character-friendly reference selection" | [EX-10](../experiments/tickets/EX-10-the-reference-must-not-supply-the-mouth/README.md) |
| ColorJitter only on the lips-encoder input | Intentional | README: "*only* to the frame feeding the lips encoder … forcing z_lips to encode geometry only". v3 does not say which tensors are jittered (PAPER.md §3) | [EX-06](../experiments/tickets/EX-06-colour-augmentation-of-the-whole-stage-1-sample/README.md) |
| Cross-reconstruction and alternating strategies | Intentional | README: stops the editor copying the reference's mouth. ADR-002: with self-reconstruction alone the editor ignored z_lips. The default config is `self_recon` | [EX-18](../experiments/tickets/EX-18-self-reconstruction-against-cross-reconstruction/README.md) |
| The cross-reconstruction perceptual terms judge the whole image against frame B | Intentional ([D3](#d3-the-whole-image-perceptual-term-in-cross-reconstruction-is-deliberate-and-undecided)) | Oliver: a cohesive face without a seam | [EX-19](../experiments/tickets/EX-19-a-seamless-face-without-a-muted-mouth/README.md) |
| Stage 2: mel features, a 1D CNN and a causal TCN instead of wav2vec 2.0 and a flow-matching transformer | Intentional | README table. Its non-causal GroupNorm is a bug (below) | [EX-12](../experiments/tickets/EX-12-pretrained-streaming-speech-features/README.md) tests the speech features only; no ticket tests the TCN against v3's 150M transformer ([RS-09](tickets/RS-09-paper-md-s-addendum-checked/README.md)) |
| The reference's mouth blurred (σ ≤ 15, p = 0.8) | Intentional, unconfirmed (D4) | A repo addition with its own config keys. Its docstring: when σ is large the model must rely on z_lips (`training_strategy.py:197-203`) | [EX-10](../experiments/tickets/EX-10-the-reference-must-not-supply-the-mouth/README.md) |
| An EMA of the weights | Intentional, unconfirmed (D4) | A repo addition; not in v3. The old docs say only "for stable models". Its BatchNorm statistics are a bug (below) | |
| 50 epochs, batch 24, cosine from 2e-4 (about 35k steps). Today's recipe: 100 epochs, batch 16, cosine from 1e-4 ([RECIPE.md](../RECIPE.md)) | Intentional, unconfirmed (D4) | A budget choice in the experiment configs; the old docs give no reason | [EX-17](../experiments/tickets/EX-17-train-as-long-as-the-paper/README.md) |
| z_lips as the sum of two 32-D vectors | Reading of an unclear paper | v3 §3.1.1 writes a sum; its Fig. 4, §5 and Table A.3 describe 12-D concatenated. Commit `b52bcd4` set the sum "to match paper" | [EX-08](../experiments/tickets/EX-08-z-lips-as-in-v3/README.md) |
| 52 input channels split 4 + 16 + 32 | Reading of an unclear paper | v3 gives the total only | [EX-08](../experiments/tickets/EX-08-z-lips-as-in-v3/README.md) |
| No emotion class, no K reference vectors in Stage 2 | Not implemented | README: "Not implemented" | [EX-13](../experiments/tickets/EX-13-stage-2-conditioning-from-v3/README.md) |
| No distilled inference encoder | Not implemented | README: "Pending" | |
| No paste-back into the full frame | Not implemented | v3 describes none either | [EX-07](../experiments/tickets/EX-07-compositing-where-the-seam-sits/README.md) |
| Stage 2's optimiser: AdamW at 1e-4, weight decay 1e-4, halved after 5 validations without improvement, against v3's AdamW at a constant 5e-5 (§4.2) | Unrecorded; an incumbent under D4 (found by [RS-09](tickets/RS-09-paper-md-s-addendum-checked/README.md), 2026-12-13) | `train_stage2.py`, `models/config.py` | (none) |
| Stage 2's window: 50 frames (2 s at 25 fps), against v3's T = 60 (Table A.3; v3 gives no frame rate) | Unrecorded; an incumbent under D4 (found by [RS-09](tickets/RS-09-paper-md-s-addendum-checked/README.md)) | `data/config.py`, `models/audio_predictor.py`; inference windows of the same length ([BUG-23](../bugs/tickets/BUG-23-stage-2-sees-more-history-at-inference-than-in-training/README.md)) | (none) |
| The mouth-crop branch of the lips encoder: four stride-2 convolutions on a 64 × 64 crop, against v3's trainable ResNet-50 (Fig. 4; "a lightweight ResNet" in §5) | Unrecorded; an incumbent under D4 (found by [RS-09](tickets/RS-09-paper-md-s-addendum-checked/README.md)) | `models/flashlips_encoder.py` | [EX-08](../experiments/tickets/EX-08-z-lips-as-in-v3/README.md) changes only its width |
| LipsChange's reference: a frame of the curated pool, where v3's Fig. 3 appears to feed the input frame itself (a reading of the diagram; the text names none) | Unrecorded (found by [RS-09](tickets/RS-09-paper-md-s-addendum-checked/README.md)) | `lipschange_trainer.py`; at inference the pool's first frame | [RS-08](tickets/RS-08-why-our-lipschange-moves-the-mouth-less/README.md) |
| Inference runs the masked Stage 1 editor, not LipsChange mask-free | Decided (Oliver, 2026-12-15, [D8](#d8-the-model-that-runs-is-whichever-ranks-first-base-or-lipschange)): the model that runs is whichever checkpoint ranks first by DA-03's rule on the selection clip, a Stage 1 editor or a LipsChange fine-tune of one | In v3 the masked editor only trains LipsChange, which is the model that runs (PAPER.md addendum, point 6). Ours runs the masked editor because LipsChange has only run as two 10-epoch trainings, and both moved the mouth less than their base ([EX-02](../experiments/tickets/EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md), [BUG-21](../bugs/tickets/BUG-21-lipschange-cannot-train-on-today-s-stage-1/README.md)). The choice does not change the speed: both are one U-Net of the same size, and our hole is one fixed region per character, so zeroing it costs one multiplication. What it changes is the image (no hole edge; collar and background left as they are) against the motion. Oliver (2026-12-13): LipsChange may trade some of its base's motion for quality, and should come as close to its base's motion as it can | [EX-32](../experiments/tickets/EX-32-lipschange-trained-longer/README.md), [RS-07](tickets/RS-07-what-lipschange-is-for/README.md), [RS-08](tickets/RS-08-why-our-lipschange-moves-the-mouth-less/README.md) |

### Bugs against the code's own intent

These are defects whatever the paper says (AUDIT.md §1, §3, §5; each one filed is re-read in the code by the main session). They are tickets in [bugs](../bugs/README.md):

- The EMA update copies parameters only, so the EMA lips encoder's BatchNorm statistics never change, and the loader prefers that encoder.
- Inference and the Stage 2 targets crop the mouth with a default box; training crops it with the mask's box.
- The latent-space flip rests on `flip(encode(x)) == encode(flip(x))`, which the code's own comment asserts and which does not hold for the VAE.
- The "causal TCN" uses GroupNorm over time, so audio from later in a chunk changes earlier frames.
- The alternating strategy ignores the reference-blur settings in its config.
- The other items in AUDIT.md §5 (the Stage 2 `NameError`, the wrong `source_indices.npy` folder, the resume schedule, the landmark indices, the silent fallbacks against AGENTS.md, and the rest).

One finding sat between the two classes, the cross-reconstruction perceptual loss. It was filed as BUG-05 and is now a deliberate design choice under test ([D3](#d3-the-whole-image-perceptual-term-in-cross-reconstruction-is-deliberate-and-undecided)).

## D2: Fix the bugs before any architectural experiment

Decided by Oliver, 2026-12-07.

The [bugs](../bugs/README.md) are a category of their own, and they come first. Several can produce the two symptoms on their own (the EMA encoder's statistics, the mouth-crop box, the latent flip), and an experiment run on top of them measures the bugs, not the idea. The baseline run ([EX-02](../experiments/tickets/EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md)) waits for bug groups 1 to 3; the architectural experiments wait for the baseline. None of the bug fixes needs the dataset, so they can start while it is downloaded and prepared.

## D3: The whole-image perceptual term in cross-reconstruction is deliberate, and undecided

Decided by Oliver, 2026-12-07.

In a cross-reconstruction sample the VGG and VGGFace terms compare the whole output with frame B, the mouth region included (`losses.py:494-505`). This is deliberate: judging the mouth region against frame A alone fits that region to A and nothing ties it to the face around it, so the output shows a seam; judging the whole image against B drives a cohesive face. Its cost is that B's mouth becomes a target too, which mutes the mouth and overfits easily to an almost motionless animation. Whether it was the right choice is not decided, and this trade-off is one of the main reasons the project stopped in June 2026.

So it is not a bug (it was filed as BUG-05, now [EX-19](../experiments/tickets/EX-19-a-seamless-face-without-a-muted-mouth/README.md)). It is the incumbent under D1, tested against alternatives that give the mouth's shape and the face's appearance separate sources. [RS-05](tickets/RS-05-a-cohesive-face-without-a-muted-mouth/README.md) researches those alternatives, and EX-19 tries them alongside the incumbent. The [visual](../experiments/tickets/EX-19-a-seamless-face-without-a-muted-mouth/visual.html) explains the composition.

## D4: Additions whose purpose is not recorded are incumbents too

Decided by Oliver, 2026-12-07.

The reference-mouth blur, the EMA of the weights and the training budget were added without a recorded reason, and Oliver cannot confirm one; the old design records (`docs/old-stale-docs/`, deleted after commit 29519cd) do not give one either. They are treated as deliberate deviations under D1: they stay as they are until an experiment shows them worse, and each may help or hurt. Bugs inside them are still bugs (the EMA's BatchNorm statistics, [BUG-01](../bugs/tickets/BUG-01-the-ema-models-never-update-their-batchnorm-statistics/README.md)).

## D5: Hyperparameters are ours to find, not the paper's to copy

Decided by Oliver, 2026-12-13.

Ours is a different model: one character, minutes of footage, a smaller audio model. Batch sizes, learning rates and their schedules, training lengths and Stage 2's window are set by our own search, not taken from v3. Where v3 gives a value, it is a data point, not a target, and a ticket does not cite it as the value to reach (v3 gives no LipsChange batch size at all). Today's values stay the incumbents under D1 until that search runs; it runs once the recipe's structure is settled, so that it is done once.

## D6: Quality before speed

Decided by Oliver, 2026-12-13.

First the whole pipeline works end to end, with a measured baseline of its output, and the audio-driven mouth reaches good quality. Speed work, which may trade quality for speed, comes after. Real-time stays the goal, and D1's rule still counts speed when an experiment is judged; what waits is work whose only aim is speed (timing every step and optimising it, the distilled lips encoder of [EX-31](../experiments/tickets/EX-31-the-distilled-lips-encoder/README.md), the fp16 VAE of [EX-20](../experiments/tickets/EX-20-an-fp16-vae/README.md)).

## D7: The reference comes from the frame's own video

Decided by Oliver, 2026-12-15.

In training, each frame's reference image is drawn from the same video (for the Obama addresses, the same address) as the frame. At inference the driver is audio and the reference is a frame of the clip being edited, so the reference always shares the frame's session: its age, light, room and camera. A reference from another session would teach the model that the reference's look does not match the frame, and so to ignore it ("in final actual use the reference frame will be the actual mouth position and the driver will be audio so it makes sense for reference frames to be from the same video").

On a character prepared from one video nothing changes. It matters once Stage 1 trains on many sessions ([EX-27](../experiments/tickets/EX-27-stage-1-on-more-footage-of-the-same-character/README.md)), where the code draws the reference per video.

## D8: The model that runs is whichever ranks first, base or LipsChange

Decided by Oliver, 2026-12-15.

LipsChange (Stage 1.5) is kept as a fine-tune of the Stage 1 editor, not as a rival to it. The model that runs at inference is the checkpoint that ranks first by DA-03's rule on the selection clip, whether it is a Stage 1 editor or a LipsChange fine-tune of one ("Can't we just use the #1 model regardless if its coming from LipChange or the original model? [...] We can use whatever performs better").

- **Recipe decisions stay base against base.** A change to Stage 1 is adopted by its own rule, two seeds against the incumbent's two seeds, without LipsChange.
- **LipsChange is trained again only from a new best base:** when a Stage 1 change is adopted, LipsChange on real pairs is fine-tuned from the new base's pick, scored beside it, and the leaderboard decides which of them runs ("We don't always have to train LipsChange, only when we make improvements on a base vs base comparison").
- **Nothing else changes at inference:** a LipsChange run carries its base's lips encoder, so a Stage 2 trained on the base drives either editor, and both are the same U-Net, so the speed is the same. `inference/audio_to_video.py` takes either.

It settled [EX-33](../experiments/tickets/EX-33-lipschange-on-real-pairs/README.md), where seed 43 did not place above both Stage 1 bases on the selection clip, though each seed beat its own base on both clips.
