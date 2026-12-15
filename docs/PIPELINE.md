# The pipeline, step by step: ours and the paper's

As of 2026-12-13, `dev`. Chapter 1 walks through what this repository does, from a video of the character to a lip-synced video. Chapter 2 walks through FlashLips v3 (the paper) in the same order and says where ours differs. Where a difference has a ticket or a decision, it is linked; the paper's own wording and its gaps are in [PAPER.md](tickets/research/PAPER.md).

Words used throughout:
- **z_lips, the mouth code:** a short vector per frame that says what shape the mouth has (open, round, closed) and, ideally, nothing else.
- **The editor (Stage 1):** the network that paints a mouth into a frame of the character, given the frame, a reference frame and a mouth code.
- **The lips encoder:** the network that reads a mouth code off a real frame.
- **Stage 2, the audio model:** the network that predicts a mouth code from audio.
- **The hole:** the part of the frame the editor is not shown and has to paint.

## Chapter 1: our pipeline

### 1.1 Preparing a clip (once per clip, offline)

`preprocessing/prepare_character.py` and `extract_blendshapes.py`; [DA-01](tickets/data/README.md) has the footage.

1. **Frames and audio.** The video is read at 25 frames per second; its audio at 16 kHz, shifted by the clip's measured audio offset ([DA-02](tickets/data/README.md)).
2. **Face detection and landmarks**, every frame: InsightFace finds the face, its five detector points and 106 landmarks.
3. **The crop**, every frame: a similarity transform (scale, rotation, shift) fitted on seven points that do not move with the mouth (eye corners, brows, the nose bridge: "stable points", [EX-24](tickets/experiments/tickets/EX-24-an-alignment-that-ignores-the-mouth/README.md), adopted 2026-12-12) cuts a 256 × 256 face crop. Every later step works on crops; nothing pastes them back into the full frame yet ([EX-07](tickets/experiments/tickets/EX-07-compositing-where-the-seam-sits/README.md)).
4. **Blendshapes**, every frame, for training only: MediaPipe's face landmarker gives 52 expression coefficients (jawOpen, mouthPucker, ...).
5. **The hole**, once per character: one fixed region in crop coordinates, the same for every frame, so that its outline cannot tell the editor how open the edited frame's mouth was ([EX-22](tickets/experiments/tickets/EX-22-the-mask-must-not-tell-the-mouth/README.md)). Today's is the Rectangle hole: the bounding box of every training frame's mouth-and-jaw region, raised 16 px, mirrored for flipped samples ([EX-25](tickets/experiments/tickets/EX-25-a-larger-hole/README.md)). On today's crop it runs from just above the nose's base to the bottom edge.
6. **Latents**, for the training clip: the frozen SDXL VAE encodes every crop, whole and with the hole zeroed, to a 32 × 32 × 4 latent once, so training never runs the VAE's encoder.
7. **The reference pool**: a curated set of the character's frames that serve as reference frames.

### 1.2 Stage 1: the editor and the lips encoder, trained together

`training/train_stage1.py`; the recipe is in [RECIPE.md](tickets/RECIPE.md).

**The lips encoder** turns a real frame into z_lips (`models/flashlips_encoder.py`):
- **Blendshape branch:** the frame's 52 blendshapes → a small MLP (52 → 128 → 32).
- **Mouth-crop branch:** a 64 × 64 crop around the lips → four 3 × 3 convolutions of stride 2 (32, 64, 128 and 128 channels) → average pooling → a linear layer → 32 numbers.
- **z_lips** is the sum of the two: 32 numbers.
- ColorJitter is applied to the encoder's input only, so that z_lips cannot carry the lips' colour or the light.

**The editor** (`models/visual_editor.py`) paints the mouth:
1. The frame, with the hole zeroed, → the VAE latent `z_masked` (4 channels, 32 × 32).
2. A reference frame of the same character (from the pool; in training its mouth is blurred, up to σ 15 px, in 80% of batches) → its VAE latent → a small trainable network → 16 channels.
3. z_lips, repeated over the 32 × 32 grid → 32 channels.
4. The three stacked (4 + 16 + 32 = 52 channels) → a U-Net (33 residual blocks at 128, 256 and 512 channels) → a 4-channel correction Δz.
5. `z_masked + Δz` → the frozen VAE decoder (fp32) → the 256 × 256 crop with a new mouth.

**What it trains on:** the 5,688 training frames of one address (`obama_bench_train`, 4.7 minutes in all with its validation frames), for 100 epochs at batch 16 and learning rate 1e-4 (about 35k steps), with an average of the weights over time (EMA) kept beside the live weights.
- **Self-reconstruction (85%):** the frame's own z_lips, and the frame itself as the target. The editor learns to repaint the hole from z_lips, the reference and the face around the hole.
- **Shape-judged cross samples (15%,** adopted 2026-12-13, [EX-19](tickets/experiments/tickets/EX-19-a-seamless-face-without-a-muted-mouth/README.md)): another moment's z_lips. No real frame shows that mouth on this frame, so the painted mouth is judged by its shape: a frozen lips encoder compares it with the moment the code came from.
- **Losses:** the paper's (pixel L1 in the hole and on the lips, latent L1, VGG perceptual, VGGFace identity, at the paper's weights), plus the shape term for the cross samples.

**The checkpoint** used later is picked on the selection clip by DA-03's rule and reported on the test clip ([DA-03](tickets/data/README.md)).

### 1.3 Stage 1.5: LipsChange (a fine-tune of each new best base)

`training/train_lipschange.py`. A copy of the editor is fine-tuned to edit the whole frame, with no hole, beside its base's lips encoder. Two kinds of training pair: **real pairs** (`--pairs real`, [EX-33](tickets/experiments/tickets/EX-33-lipschange-on-real-pairs/README.md)), where a donor frame of the same footage has its hole region pasted into the input and the real frame is the target; and the earlier synthetic pairs, made by the frozen editor (two thirds a real frame as input and the frozen editor's output for another moment's code as the target, one third the other way round), whose mouth moved less than its base's ([BUG-21](tickets/bugs/README.md)). **It is fine-tuned again from each new best Stage 1 base, and the model that runs is whichever of the two ranks first by DA-03's rule** ([D8](tickets/research/DECISIONS.md#d8-the-model-that-runs-is-whichever-ranks-first-base-or-lipschange), 2026-12-15). Today that is LipsChange on real pairs on Framing A #1, EMA 29: 1st of 66 on the selection clip, its base 5th; it keeps its base's sync and improves the seam and the sharpness, at a little more leak.

### 1.4 Stage 2: the audio model

`training/train_stage2.py`, `models/audio_predictor.py`, `models/audio_encoder.py`.

1. **The targets:** the frozen lips encoder of the Stage 1 checkpoint it will drive reads every training frame: one 32-number z_lips per frame. Stage 2 learns that encoder's codes, so a Stage 2 model belongs to one Stage 1 model (`models/provenance.py` refuses other pairs).
2. **The audio:** 16 kHz → an 80-band log-mel spectrogram at 100 frames per second → a 1D CNN (256 channels) → features at the video's 25 frames per second.
3. **The predictor:** a causal temporal convolution network (6 layers, 256 channels) trained by flow matching: it learns to turn random noise into the z_lips sequence, guided by the audio. "Causal" means a frame sees only past audio plus 3 frames (120 ms) ahead, which is what streaming needs.
4. **Training data:** the training address cut into 2-second (50-frame) chunks along Stage 1's splits, pauses over 0.4 s cut out: 47 chunks, 2.8 minutes of speech ([EX-30](tickets/experiments/tickets/EX-30-stage-2-s-training-data/README.md)). AdamW at 1e-4, halved when validation stalls.

### 1.5 Inference: audio to video

`inference/audio_to_video.py`:
1. **Audio → z_lips:** mel spectrogram → Stage 2, 10 integration steps from noise, each frame predicted from a 2-second window → one z_lips per video frame.
2. **The frames to edit:** the saved crops of a prepared clip (step 1.1 ran beforehand, offline). If the audio is longer than the clip, the frames go back and forth.
3. **The reference:** the first frame of the clip's reference pool, encoded by the VAE once.
4. **Each frame:** the hole zeroed (the same fixed region every frame) → VAE encoder → the editor with the reference and the frame's z_lips → VAE decoder.
5. **Output:** the edited crops with the audio. No paste-back into the full frame.

**No lips encoder runs here.** Its jobs are in training: in Stage 1 it defines the mouth code, and for Stage 2 it labels the targets. At inference the mouth code comes from audio. The lips encoder also runs in the evaluation harness: cross-driven scoring reads a driver frame's code with it and gives that code to the editor (`evaluation/stage1.py`).

**Nothing in this path has been timed.** Speed work comes after the audio-driven mouth looks good ([DECISIONS.md](tickets/research/DECISIONS.md), D6).

## Chapter 2: the paper's pipeline, against ours

The paper trains the same three stages in the same order. The paper's numbers below come from v3's text, figures and appendix tables (PAPER.md §2-3 and its addendum).

### 2.1 Preparing the data

**The paper:** gives no resolution, crop or alignment procedure. Its figures show square head-and-shoulders crops, with a rectangular mouth mask during training. It trains Stage 1 on images of many speakers and Stage 2 on audio-video data.

**Ours:** one character, one address of 4.7 minutes for training, crops fitted on stable points at 256 px, a fixed hole per character. Pre-computed latents are our addition, for speed.

### 2.2 Stage 1: the editor and the lips encoder

**The paper's lips encoder** (Fig. 4):
- **Expression branch:** a frozen, pretrained expression network (EmoPortraits' ResNet-50, on an aligned face) → 128 numbers → an MLP → **8 numbers**.
- **Mouth-crop branch:** the mouth crop → a trainable ResNet-50 → **4 numbers**.
- **z_lips:** the two **concatenated, 12 numbers**.

**Ours, against it:**

| | The paper | Ours | Status |
|---|---|---|---|
| Expression branch | Frozen ResNet-50 expression network on the face | MediaPipe's 52 blendshapes, pre-extracted, through an MLP | Intentional: identity-free by construction and no backbone on the GPU (DECISIONS.md, D1) |
| Mouth-crop branch | A ResNet-50 (about 23M weights before its head) | Four small convolutions on a 64 × 64 crop | Not recorded as a choice; the incumbent until a run says otherwise (D4). [EX-08](tickets/experiments/tickets/EX-08-z-lips-as-in-v3/README.md) changes only its width |
| z_lips | 12 numbers: 8 + 4, concatenated | 32 numbers: 32 + 32, summed | A reading of the paper (§3.1.1 writes a sum). The paper's Table 5 ties a wider mouth-crop part to more appearance leaking into the code; [EX-08](tickets/experiments/tickets/EX-08-z-lips-as-in-v3/README.md) tests 12-D |

**The editor** is the same design in both: masked latent + reference features + z_lips repeated over the grid → U-Net (33 residual blocks, as the paper's Table A.1) → a correction added to the masked latent → the frozen SDXL VAE decoder. The paper gives the total of 52 input channels but not its split; ours is 4 + 16 + 32.

**Training:**

| | The paper | Ours |
|---|---|---|
| Data | Many speakers, images only | One character, 5,688 frames |
| Budget | 1M iterations, batch 32, AdamW, OneCycle from 1e-4 | 100 epochs (about 35k steps), batch 16, 1e-4 |
| Mix | Self-reconstruction | Self-reconstruction plus 15% shape-judged cross samples (ours) |
| Losses | Eq. 9 | Eq. 9 at the same weights, plus the shape term |
| Hole | Rectangular in the figures; how it is placed is not said | One fixed region per character |

The budgets differ because the data differs: one character memorises its 4.7 minutes from about epoch 33 ([EX-17](tickets/experiments/tickets/EX-17-train-as-long-as-the-paper/README.md)). Batch size and learning rate are ours to search, not the paper's to copy (D5).

**The distilled lips encoder (paper only).** In the last 200k iterations of Stage 1 the paper trains a student, one ResNet-34, to reproduce the 12-number code straight from the image. The teacher needs face alignment and a mouth crop; the student does not, so it is cheaper at inference. Its only job at inference is step 2.5's reference vectors. We have none ([EX-31](tickets/experiments/tickets/EX-31-the-distilled-lips-encoder/README.md), parked until the recipe is locked in).

### 2.3 Stage 1.5: LipsChange

**The paper:** LipsChange starts as a copy of the trained editor and fine-tunes for 200k iterations on pairs the frozen editor makes, two thirds real → synthetic and one third synthetic → real, with the mouth code drawn from another person's mouth. Then it edits whole frames, with no mask. **It is the model that runs at inference;** the masked editor is only its teacher. The paper's reason is image quality without a mask: fewer mouth glitches and flicker, steadier background and facial detail (§C.1). Its own table shows cross-audio sync about equal with it or a little lower ([RS-07](tickets/research/tickets/RS-07-what-lipschange-is-for/README.md)).

**Ours:** the same pair scheme, one 10-epoch rehearsal (about 14k steps), not in the inference path. With one character there is no other person's mouth to borrow; the code comes from another moment of the same speech.

**Speed:** LipsChange and the masked editor are the same U-Net, so a frame costs the same with either. Our hole is one fixed region per character, so zeroing it is one multiplication; the paper's case against masks is aimed at methods that compute a mask per frame from face parsing or landmarks.

### 2.4 Stage 2: the audio model

| | The paper | Ours | Status |
|---|---|---|---|
| Audio features | wav2vec 2.0, pretrained (512 numbers per frame) | 80-band mel spectrogram and a small CNN, trained | Intentional. [EX-12](tickets/experiments/tickets/EX-12-pretrained-streaming-speech-features/README.md) tests pretrained streaming features |
| Other inputs | A 7-class emotion read from the audio; K = 4 reference mouth codes of the person | None | Not implemented ([EX-13](tickets/experiments/tickets/EX-13-stage-2-conditioning-from-v3/README.md)) |
| The predictor | A 150M-weight transformer (8 blocks, width 1024), flow matching | A causal convolution network (6 layers, width 256), flow matching | Intentional (D1). No ticket compares the two |
| Window | 60 frames | 50 frames (2 s), 120 ms look-ahead | Ours to search (D5) |
| Optimiser | AdamW, constant 5e-5 | AdamW, 1e-4, halved when validation stalls | Ours to search (D5) |
| Targets | The frozen lips encoder's codes of the real frames | The same | |

### 2.5 Inference

**The paper** (Fig. 3, panel 3):
1. Audio → wav2vec 2.0 and the emotion encoder.
2. K = 4 reference mouths from the video being edited → the distilled lips encoder → 4 reference codes.
3. The transformer, by flow matching, → z_lips per frame (the number of steps is not given).
4. Each frame, whole, → the VAE encoder → **LipsChange** → the VAE decoder.
5. No paste-back is described.

The paper reports over 100 frames per second for the U-Net variant.

**Ours:**
1. Audio → mel spectrogram (no emotion, no reference codes).
2. The causal network, 10 steps → z_lips per frame.
3. Each frame, with the fixed hole zeroed, → the VAE encoder → **the masked editor** → the VAE decoder.
4. No paste-back.

Both pipelines also need a face crop for each frame of a new video, which neither times here. Ours cuts it during preparation, offline, with InsightFace. The paper does not describe its crop.

## What differs, in one list

| Step | Difference | Where it stands |
|---|---|---|
| Lips encoder, expression part | Blendshapes + MLP against a frozen ResNet-50 | Intentional |
| Lips encoder, mouth-crop part | Four small convolutions against a ResNet-50 | Incumbent (D4); EX-08 |
| z_lips | 32-D summed against 12-D concatenated | EX-08 |
| Distilled encoder | None | EX-31, parked |
| Stage 1 data and budget | One character, 35k steps, batch 16 against many speakers, 1M at batch 32 | Ours to search (D5); EX-17, EX-27 |
| Stage 1 mix | 15% shape-judged cross samples added | Adopted 2026-12-13 (EX-19) |
| Hole | One fixed region per character | Adopted (EX-22, EX-25); on the new framings an oval (EX-29) |
| Crop | Stable points, 256 px; the paper gives none | Adopted (EX-24); EX-29 reframes it |
| The model that runs | The masked editor against LipsChange | Whichever ranks first by DA-03's rule, base or its LipsChange fine-tune (D8, 2026-12-15); today LipsChange on real pairs on Framing A #1 (EX-33) |
| Stage 2 features | Mel + CNN against wav2vec 2.0 | Intentional; EX-12 |
| Stage 2 conditioning | Audio alone against audio + emotion + 4 reference codes | EX-13 |
| Stage 2 predictor | Small causal network against a 150M transformer | Intentional; untested |
| Stage 2 window and optimiser | 50 frames, 1e-4 with cuts, against 60 frames, constant 5e-5 | Ours to search (D5) |
| Paste-back | None in either | EX-07 |
