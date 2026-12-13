# EX-34: A cheaper crop at inference

| | |
|---|---|
| **Type** | Experiment (a speed-up of the inference path; no quality gain expected) |
| **Category** | Speed |
| **Source** | Oliver (2026-12-13), while going through the pipeline ([PIPELINE.md](../../../../PIPELINE.md)) |
| **Depends on** | A measured baseline of the whole inference path ([D6](../../../research/DECISIONS.md#d6-quality-before-speed): quality first, then speed). Route B also needs a LipsChange that matches its base ([EX-33](../EX-33-lipschange-on-real-pairs/README.md)) |
| **Related** | The stable-point alignment ([EX-24](../EX-24-an-alignment-that-ignores-the-mouth/README.md)), the hole's shape and a hole that moves ([EX-28](../EX-28-the-hole-s-shape/README.md)), the crop with the chin ([EX-29](../EX-29-a-crop-with-room-below-the-chin/README.md)), the distilled lips encoder ([EX-31](../EX-31-the-distilled-lips-encoder/README.md)), the fp16 VAE ([EX-20](../EX-20-an-fp16-vae/README.md)) |
| **Baseline** | Today's crop: the detector, then the 106-point network, then a fit on seven of its points |
| **Estimate** | A profile of today's crop first (an hour). Each route after it: days of code, and a Stage 1 run for route B |
| **Status** | Parked (2026-12-13): speed work, after quality (D6). Ideas written down so they can be picked up later; nothing measured yet |

## What the crop costs today

Every frame of the target video goes through `prepare_character` before inference (`scripts/preprocessing/face_extraction.py`):

1. **The detector** (InsightFace `det_10g`, SCRFD, on a 640×640 input) gives the face's box and five points: the eyes, the nose's tip and the mouth's corners.
2. **The 106-point network** runs on the box and gives the face's 106 landmarks.
3. **The crop** is a similarity (scale, rotation, shift) fitted on seven of the 106 points that do not move with the mouth: the four eye corners and three at the top of the nose bridge (`PIPELINE_CONFIG.STABLE_LANDMARK_IDX`, [EX-24](../EX-24-an-alignment-that-ignores-the-mouth/README.md)). The nose below the bridge's top moves with the opening, so it is left out.

What the 106 points are used for besides the crop:
- **In training:** the lips masks of the losses, and the fixed hole, which was fitted once from the training frames' landmarks.
- **At inference:** nothing else. The hole is fixed in crop coordinates, so `audio_to_video.py` loads the landmarks but a fixed hole reads none of them.

So at inference the 106-point network is there for the crop alone.

**Two costs not yet measured** (I): the detector at 640×640 likely costs more than the 106-point network on its small box; and both are likely small next to the editor's VAE and U-Net. The profile settles both before any route is picked.

**A waste found on the way** (V, from the code): `FaceExtractor` builds InsightFace's `FaceAnalysis` (`buffalo_l`) with all its modules unless `allowed_modules` is given, and `prepare_character` gives none. So preparation also loads and runs the 3D 68-point model, gender and age, and face recognition, which nothing uses. `tools/video_screen.py` already restricts them.

## The routes

**Route A: the shortcut, a crop from the detector's own points.** Fit the crop on the detector's five points without the 106-point network. The detector already runs today, so this drops a network rather than replacing one. Of the five points, the mouth corners move with the mouth (the leak EX-24 removed), and so does the nose's tip, a little. That leaves the two eye centres, which fix a similarity exactly but nothing more, smoothed over time. Whether they hold the crop as steadily as the seven, and leak nothing through blinks, is the question (EX-24 measured the seven's jitter: eye-corner distance sd 0.47 px). I

**Route B: Oliver's route, a cheap crop and a hole that moves.**
- **A cheap detector makes the crop:** a smaller or lower-resolution face detector, or one detection every few frames with tracking between them. The crop is then a box around the face, larger and less precisely placed than today's.
- **The 106 points place the hole in training:** in a crop that does not follow the face precisely, a fixed hole would sit in a different place on the face in each frame. So the hole moves in each frame, its position set from the 106 points that do not move with the mouth; its shape stays fixed. This is EX-28's hole that moves.
- **LipsChange removes the 106 points at inference:** LipsChange needs no hole, so at inference only the cheap detector runs. LipsChange still needs a crop.

**Ways to make any detector cheaper:** a lower input resolution (the face fills much of the frame in this footage), a smaller model, and tracking between detections, since the camera and the head move slowly. I

## What to do when it is picked up

1. Profile the inference path per frame: the detector, the 106-point network, the fit, the editor's VAE and U-Net. Restricting `allowed_modules` to the detector and the 106-point network can go in at any time: it changes no crop.
2. If the crop's share is large enough to matter: route A on the selection clip, the crop's jitter and DA-03's scores against today's crop.
3. Route B only if LipsChange is the model at inference by then ([DECISIONS.md](../../../research/DECISIONS.md): undecided).

## Done when

The inference path's time per frame is measured with today's crop and with the route picked, and the route scores within DA-03's noise of today's crop on the selection clip.
