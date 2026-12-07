# Landscape: open-source real-time lip-sync for one known character (December 2026)

Output of [RS-02](tickets/RS-02-open-source-landscape/README.md).

| | |
|---|---|
| **Date** | 2026-12-07 |
| **Status** | Research only. Nothing is decided |
| **Sources** | GitHub repos, issues and the GitHub API (licence, stars, `pushed_at`, all read 2026-12-07); arXiv abstracts and HTML papers; Hugging Face and ModelScope model cards; the [talking-face-arxiv-daily](https://github.com/liutaocode/talking-face-arxiv-daily) tracker (pushed 2026-12-06) for the late-2026 sweep. Nothing was installed or run. |

## How to read this

- **V**: verified in a primary source on 2026-12-07. The link is next to the claim, or in the row or block it sits in.
- **I**: inferred. The basis is stated.
- **?**: not found, or not measured by anyone.
- All speeds are the authors' own numbers on the GPU they name. Nobody has measured these models on our hardware.
- "Streaming" means audio can be fed in chunks and frames come out before the clip ends. "Video-to-video" (V2V) means the model edits the character's own footage, so pose, body and scene come from that footage. "Image-to-video" means the model generates the head from one still image.
- The use case is the one in the ticket: one character that moves, changes pose and appears in different scenes; live speech from one or several voices; at least 25 fps end to end on an RTX 4090/5090; low audio-to-video latency; an expressive mouth; no colour seam.
- Repo facts (licence SPDX, stars, last push) come from `https://api.github.com/repos/OWNER/REPO`. "NOASSERTION" means GitHub could not match the licence file to a standard licence.

---

## 1. Shortlist and recommendation

No open project meets the whole use case. Every candidate misses at least one of: edits the character's own video, takes streaming audio, reaches 25 fps on a 4090/5090, has training code for one identity, avoids a colour seam.

| | **ComplexSync, 1-step model** | **MuseTalk 1.5** | **Lip Forcing 1.3B** | **Ditto + Talk Like You** | **SoulX-FlashHead Lite / LeapTalk** |
|---|---|---|---|---|---|
| Repo | [Playmate111/ComplexSync](https://github.com/Playmate111/ComplexSync) | [TMElyralab/MuseTalk](https://github.com/TMElyralab/MuseTalk) | [cvlab-kaist/LipForcing](https://github.com/cvlab-kaist/LipForcing) | [antgroup/ditto-talkinghead](https://github.com/antgroup/ditto-talkinghead), [BQ-Wang0511/TalkLikeYou](https://github.com/BQ-Wang0511/TalkLikeYou) | [Soul-AILab/SoulX-FlashHead](https://github.com/Soul-AILab/SoulX-FlashHead), [zhangrongxiang/LeapTalk](https://github.com/zhangrongxiang/LeapTalk) |
| What it is | Latent mouth editor: SD-VAE, SD1.5-style UNet, Whisper-tiny, distilled to 1 step. 512 px training. V ([README](https://github.com/Playmate111/ComplexSync), [paper](https://arxiv.org/html/2609.29225v1)) | Latent mouth inpainting: SD-VAE (ft-mse), SD1.4 UNet, Whisper-tiny, 1 step, 256 px face. V ([README](https://github.com/TMElyralab/MuseTalk)) | Causal autoregressive diffusion on Wan2.1, 2 steps, 512 px. V ([README](https://github.com/cvlab-kaist/LipForcing)) | Ditto: diffusion in LivePortrait's motion space, then LivePortrait renders. Talk Like You: one-step flow matching in an 18-D lip-motion space on top. V ([Ditto paper](https://arxiv.org/html/2411.19509), [TLY README](https://github.com/BQ-Wang0511/TalkLikeYou)) | 1.3B video diffusion on Wan2.1, distilled for streaming. LeapTalk is a 1-step LoRA on top. V ([README](https://github.com/Soul-AILab/SoulX-FlashHead), [LeapTalk](https://github.com/zhangrongxiang/LeapTalk)) |
| Keeps the character's own video | Yes, V2V. V | Yes, V2V. V | Yes, V2V. V | Yes, in video-source mode: Talk Like You keeps the video's own head pose. V ([README](https://github.com/BQ-Wang0511/TalkLikeYou)) | No. One reference image. Body and scene motion from footage is lost. V |
| Reported speed | 72.73 fps; GPU not stated. V ([paper](https://arxiv.org/html/2609.29225v1)) | 72 fps on RTX 4090 inside LiveTalking. V ([LiveTalking README](https://github.com/lipku/LiveTalking)) | 31.58 fps on one H100. V ([paper](https://arxiv.org/html/2606.11180)). On a 4090 probably under 25 fps. I (H100 has several times the BF16 throughput) | Talk Like You: 30+ fps on RTX 3090, under 4 GB. V ([README](https://github.com/BQ-Wang0511/TalkLikeYou)). Ditto: about 45 fps on H20. V ([FlashHead paper](https://arxiv.org/html/2602.07449)) | Lite: 96 fps on one RTX 4090. V ([README](https://github.com/Soul-AILab/SoulX-FlashHead)). LeapTalk: 104.7 fps on A100 at 512 px. V ([paper](https://arxiv.org/html/2608.00079)) |
| Streaming and latency | Not stated. Released inference works on 16-frame windows, so at least 0.64 s of buffering as shipped. I (from [README](https://github.com/Playmate111/ComplexSync) "How inference works") | Per-frame. 0.32–0.55 s from audio arrival to first frame on a 4090, measured by Mynah. V ([Mynah README](https://github.com/honwee/mynah)) | Causal chunks of 3 latent frames (about 12 frames, 0.48 s). Released code encodes the whole audio first, then slices it. V (research pass, [paper](https://arxiv.org/html/2606.11180)) | Ditto: streaming HuBERT with fixed KV cache, an online config, about 385 ms to first frame. V ([README](https://github.com/antgroup/ditto-talkinghead), [paper](https://arxiv.org/html/2411.19509)) | Streaming, about 1.32 s audio fragments. V ([paper](https://arxiv.org/html/2602.07449)). Mynah measured 0.79–0.90 s from audio to first frame on a 4090. V ([Mynah](https://github.com/honwee/mynah)) |
| Training on one identity | Inference only. No training code, no stage-2 distillation model. V ([README](https://github.com/Playmate111/ComplexSync)) | Training code since 2025-04-05. V. Fine-tuning reports are mixed: colour mismatch between upper and lower face after own training ([#81](https://github.com/TMElyralab/MuseTalk/issues/81)); bad sync and blur after about 2,000 min of own data ([#146](https://github.com/TMElyralab/MuseTalk/issues/146)). V | Training code included (4× H200). V | Ditto `train` branch since 2025-11-12. V. A commenter reproduced a collapse: SyncNet confidence 8.74 (stock) fell to at most 4.78 after fine-tuning on about 200 clips. V ([#83](https://github.com/antgroup/ditto-talkinghead/issues/83)) | FlashHead: no training code ([#75](https://github.com/Soul-AILab/SoulX-FlashHead/issues/75)). LeapTalk ships `train.sh`. V |
| Mouth and teeth | Dual-stream training to stop the reference leaking into teeth; LipLeak 0.0213 vs 0.0596 for the next best on HDTF. V ([paper](https://arxiv.org/html/2609.29225v1)). Untested on one identity. ? | 256 px face. Lower teeth too long ([#23](https://github.com/TMElyralab/MuseTalk/issues/23)); over-bright teeth fix ([PR #423](https://github.com/TMElyralab/MuseTalk/pull/423)). V | HDTF Sync-C 6.88 vs MuseTalk 7.94 (ground truth 7.95). The authors trade sync for fidelity. V ([paper](https://arxiv.org/html/2606.11180)) | "Teeth quality not good" ([#55](https://github.com/antgroup/ditto-talkinghead/issues/55)); some phonemes undertrained ([#73](https://github.com/antgroup/ditto-talkinghead/issues/73)). V | Lite: blurry, missing or distorted teeth on some faces ([#21](https://github.com/Soul-AILab/SoulX-FlashHead/issues/21)). LeapTalk: TAEHV decoder blurs lips at 1 step. V ([paper](https://arxiv.org/html/2608.00079)) |
| Colour seam handling | Blends with original pixels outside the mouth, then un-warps into the frame. No colour matching. V ([README](https://github.com/Playmate111/ComplexSync)) | Face-parsing mask, lower half only, Gaussian feather. V ([blending.py](https://github.com/TMElyralab/MuseTalk/blob/main/musetalk/utils/blending.py)). A 2026 Q&A reports the mouth comes out darker and less saturated. V ([volcengine](https://www.volcengine.com/article/123642)) | LatentSync mask and affine paste-back. Dark-spot artefacts on skin with the 14B model ([#7](https://github.com/cvlab-kaist/LipForcing/issues/7)). V | Crops the head and pastes it back into each frame. V ([stream_pipeline_offline.py](https://github.com/antgroup/ditto-talkinghead/blob/main/stream_pipeline_offline.py)). No colour step found. ? | No mouth seam. The whole head is pasted at the neck and hair line. V ([Mynah](https://github.com/honwee/mynah)) |
| Licence: code / weights | Apache-2.0 / not stated on ModelScope (?) | MIT / "any purpose, even commercially", but ask HDTF's owner about commercial use. V | Apache-2.0 / Apache-2.0 (HF card). V. 1.3B weights not released | Apache-2.0 / ?; Talk Like You MIT / ?. V | Apache-2.0 / mixed: DiT Apache, Lite's LTX VAE Open-RAIL-M. V ([HF](https://huggingface.co/Soul-AILab/SoulX-FlashHead-1_3B)). LeapTalk Apache / ? |
| Last push, stars | 2026-11-04, 509 | 2026-11-30 (licence docs; last code 2025-09-26), 7,159 | 2026-07-07, 143 | 2025-11-12, 944; TLY 2026-10-07, 49 | 2026-11-30, 1,277; LeapTalk 2026-10-29, 216 |
| Fit for the use case (I) | Closest open analogue to flash-lips. Benchmark it first. | Proven real-time baseline with training code. Same VAE-latent family, so same colour risks. | Best streaming V2V design. Wait for the 1.3B weights. | Real-time and can follow the character's video, but weak teeth and fragile fine-tuning. | Only if a generated head with its own motion is acceptable instead of the character's footage. |

**Recommendation.**
1. Keep flash-lips for now. Nothing open beats its design on paper for this use case. Its per-frame editor suits streaming better than ComplexSync's 16-frame windows or Lip Forcing's 0.48 s chunks. I
2. Try first: run ComplexSync's one-step model and stock MuseTalk 1.5 on held-out footage of the character, with its own voice and with another speaker. Measure fps on the 4090/5090, mouth opening against ground truth, Sync-C, and the LAB colour difference in a ring around the mask. This sets a bar. If a generic editor already beats flash-lips on both symptoms, the cause is in flash-lips' training, not its design. I
3. Borrow for the colour seam: VidDub's LAB harmonisation, about 350 lines of numpy/OpenCV, post-hoc, made causal ([§7.1](#71-colour-seam)). Also X-Dub's identical relighting of input and target during training, and TBDub's border-latent replacement.
4. Borrow for the muted mouth: VidDub's cross-audio loss, which drops the source-mouth reconstruction loss when audio is replaced. Add a sync or lip-reading loss on the editor output (LatentSync, and [2612.05183](https://arxiv.org/abs/2612.05183) on one character). Use one random reference frame or perturb the reference (ComplexSync, DynaForcing). Pick checkpoints by a sync score, not by loss ([§7.2](#72-expressiveness-muted-mouth)).
5. Replace Stage 2's mel + TCN. Use streaming HuBERT or wav2vec features, which every shortlisted model uses. Or drive the blendshape branch with NVIDIA Audio2Face-3D: streaming, ARKit-52 plus tongue, trainable on our own data, explicit mouth-gain controls, 453 fps on a 4090 ([§6](#6-streaming-avatar-systems)). Either should help with "different speakers". I
6. Switch only if the benchmark in point 2 shows ComplexSync, or later Lip Forcing 1.3B, is clearly better on both symptoms. ComplexSync would then need its own fine-tuning code.
7. Do not switch to per-identity NeRF or Gaussian heads. They assume a static camera and fixed background ([§4](#4-per-identity-3d-heads-nerf-and-gaussian-splatting)). Do not switch to image-to-video animators (FlashHead, AURA, AVTR-1) unless the product accepts a generated head with its own motion.

---

## 2. What changed since mid-2026

- **One-step and few-step video-to-video editors were released.** ComplexSync (1 step, 2026-11), Lip Forcing (2-step causal, 2026-07; small model pending), VidDub (2 steps, 2026-11, training code and data), TBDub (2 steps, 2026-09), X-Dub (2026-03). Only ComplexSync and Lip Forcing 1.3B report 25 fps or more. Neither reports it on a consumer GPU. V (sections below)
- **Image-to-video streaming became real-time on one consumer GPU.** SoulX-FlashHead Lite runs at 96 fps on a 4090 (2026-02). LeapTalk is a 1-step version of it (2026-07). AVTR-1 (2026-11) and AURA (Kyutai, 2026-11) are open-weight streaming avatars, but AURA needs an H100 for real time. V
- **Wrappers caught up.** Mynah (2026-10) publishes measured audio-to-first-frame latency on a 4090. OpenAvatarChat and OpenTalking added FlashHead. V
- **Colour harmonisation appeared as code.** VidDub and TBDub ship LAB colour correction before paste-back. No streaming wrapper ships one. V
- **The muted-mouth problem got names and fixes**: "dynamic collapse" in DMD distillation (DynaForcing), "over-smoothed" mouths from regression (PD-GS), and lip-reader supervision for one character ([2612.05183](https://arxiv.org/abs/2612.05183), 2026-12-03). Mostly papers without code. V
- **FlashLips itself:** no official code. The project page still says "Code coming soon" with no link. V ([project page](https://azinonos.github.io/FlashLips/)). RS-01 covers the paper.

---

## 3. Mouth-region editors and visual dubbing

These edit the mouth of existing frames. They fit "character moves and appears in different scenes" because pose, body and scene come from the footage. Their shared weakness is the seam where the generated region meets the original.

### 3.1 Released 2026 editors

**ComplexSync** (Guangzhou Quwan Network Technology; WACV 2027). [Repo](https://github.com/Playmate111/ComplexSync), [arXiv 2609.29225](https://arxiv.org/abs/2609.29225).
- Inference-only release on 2026-11-02: a 12-step stage-1 model and a 1-step stage-3 model on [ModelScope](https://modelscope.cn/models/alkdjfklaj/ComplexSync). No training code, no stage-2 model, no evaluation suite. V ([README](https://github.com/Playmate111/ComplexSync))
- SD VAE `sd-vae-ft-mse`, Whisper-tiny (cross-attention dim 384), UNet with temporal attention. Trained at 512×512 on 8× A100. V ([paper](https://arxiv.org/html/2609.29225v1))
- The reference latent is the aligned source frame at the same time index, not one static image. Stage 3 runs 16-frame windows with stride 15 and averages the overlap. V (README)
- **Anti-leakage, dual-stream training.** A sync stream trains only the audio cross-attention and temporal layers, uses one random reference frame and a StableSyncNet loss. A fidelity stream trains the rest with latent and VGG losses. The two are weight-averaged at intervals. V ([paper](https://arxiv.org/html/2609.29225v1)). The paper's LipLeak numbers disagree between Table 1 (0.0213) and Table 3 (0.0153, or 0.0103 with the EMA anchor). V
- Speed: 72.73 fps. GPU and inference resolution not stated. V
- Compositing: decoded latents are blended with original pixels outside the mouth, then un-warped into the frame. No colour correction. V (README). The paper does not describe the mask or the blend. V
- 509 stars, pushed 2026-11-04, Apache-2.0 code; weights licence not stated (?). Two issues, both about the release. V ([issues](https://github.com/Playmate111/ComplexSync/issues))

**Lip Forcing** (KAIST and AIPARK). [Repo](https://github.com/cvlab-kaist/LipForcing), [arXiv 2606.11180](https://arxiv.org/abs/2606.11180).
- Distils a 14B bidirectional V2V teacher (OmniAvatar-LS) into causal students that use 2 steps per chunk and no CFG. Training uses Self-Forcing DMD plus a SyncNet reward (Re-DMD). V ([README](https://github.com/cvlab-kaist/LipForcing))
- Released 2026-07-07: the 14B student, the teacher, inference and training code. The 1.3B student is "coming soon". Issue [#10](https://github.com/cvlab-kaist/LipForcing/issues/10) (2026-11-24) asks when. V
- 1.3B: 31.58 fps; 14B: 15.11 fps. Both on one H100. Time-to-first-frame 0.32 ms and 0.54 ms (compute only, not audio latency). V ([paper](https://arxiv.org/html/2606.11180))
- 14B needs about 37 GB VRAM with precomputed text embeddings; 48 GB cards work. A text encoder (UMT5-XXL) or a precomputed prompt embedding is required. V (README)
- wav2vec2-base-960h audio. LatentSync mouth mask and affine paste-back. TAEHV tiny decoder by default; the full Wan VAE is optional and slower. Sliding attention: 1 sink + 6 latent frames. V (README)
- HDTF Sync-C: 1.3B 6.88, 14B 7.59, MuseTalk 7.94, LatentSync 8.10, ground truth 7.95. V ([paper Table 1](https://arxiv.org/html/2606.11180))
- Known problem: persistent dark spots on cheeks, nose and chin with the 14B model, with both decoders ([#7](https://github.com/cvlab-kaist/LipForcing/issues/7)). V
- Apache-2.0 code and weights card, 143 stars, pushed 2026-07-07. V

**VidDub** (arXiv [2611.03404](https://arxiv.org/abs/2611.03404), 2026-11-02). [Repo](https://github.com/LAW1223/VidDub).
- Wan2.1-VACE-1.3B, distilled to 2 steps. Whisper-small audio. 512 px crops. Bidirectional 81-frame windows, so offline. V ([README](https://github.com/LAW1223/VidDub))
- Speed: about 11.3 fps on one H20. Inference needs 16–20 GB. V (README; research pass)
- Training code (2026-11-03) and training data (45,221 source videos, 85,435 clips) are public. V (README)
- **Replacement-aware supervision.** With the paired audio, the full reconstruction loss applies. With replaced audio, the source-mouth reconstruction loss is masked out and only sync supervises the mouth. The authors report cross-audio Sync-C up by 0.833. V ([abstract](https://arxiv.org/abs/2611.03404))
- **Colour harmonisation, on by default** ([code](https://github.com/LAW1223/VidDub/blob/main/viddub/full_context/color_harmonization.py)). V. Parameters: an 18 px feather; cheek anchors (22% of mask width) and a top strip (24% of mask height); a 9-frame temporal median; LAB delta clipped at (18, 20, 20); a 24 px Gaussian field; strength 0.90 on chroma and 0.35 on luminance. Details in [§7.1](#71-colour-seam).
- Licence: custom "Individual Commercial and Research". Individuals may use it commercially; companies, SaaS and APIs need written permission. V ([HF card](https://huggingface.co/AIPeanutman/VidDub)). 143 stars, pushed 2026-12-04. V

**TBDub** (Taobao Live; arXiv [2609.06144](https://arxiv.org/abs/2609.06144)). [Repo](https://github.com/TaoLiveAIGC/TBDub).
- 30-step teacher and 2-step student. HuBERT-large audio. 512 px. 7.13 fps on one H20. V ([README](https://github.com/TaoLiveAIGC/TBDub))
- Apache-2.0 for code, teacher and student. No training code. V
- Before paste-back: `color_correction_lab(generated, reference)` per clip and again over the full video. The outer one-latent ring is replaced with reference latents before decoding (`replace_border_latents_width=1`). V ([inference.py](https://github.com/TaoLiveAIGC/TBDub/blob/master/inference.py))
- 61 stars, pushed 2026-09-12. V

**X-Dub** (Kling / Kuaishou; arXiv [2512.25066](https://arxiv.org/abs/2512.25066)). [Repo](https://github.com/KlingAIResearch/X-Dub).
- Inference-only release (2026-03). The public model is Wan2.2-TI2V-5B, not the paper's internal model. 30 steps, about 21 GB, about 0.33–0.8 s per frame on an A100. V (research pass, [README](https://github.com/KlingAIResearch/X-Dub))
- Mask-free training on pairs where a mask-based inpainter alters the lips, with the real clip as target. This is the same idea as FlashLips' pseudo-pairs. V ([paper](https://arxiv.org/html/2512.25066))
- **Relighting augmentation**: identical relighting applied to the real target and its synthetic counterpart, on about 5% of the data. V (paper, App. B.4)
- Gaussian-feathered face composite; 25-frame segments bridged by 5 motion frames to avoid colour drift; a mid-noise LoRA "lip expert" with an auxiliary SyncNet loss. V (paper, §3.3 and App. B)
- Apache-2.0, 243 stars, pushed 2026-08-03. V

### 3.2 Established editors

**MuseTalk 1.5** (Tencent Music). [Repo](https://github.com/TMElyralab/MuseTalk). Shortlisted; core facts in §1.
- Per-frame generation; the README lists jitter as a limitation. V (research pass, [paper](https://arxiv.org/html/2410.10122))
- Mouth openness is controlled by `bbox_shift`, the upper boundary of the mask. V ([README](https://github.com/TMElyralab/MuseTalk))
- SyncNet loss in stage 2 (λ = 0.05), plus perceptual and GAN losses. V (research pass, paper)
- Other issues: blurry box ([#335](https://github.com/TMElyralab/MuseTalk/issues/335)), blurred facial hair ([#266](https://github.com/TMElyralab/MuseTalk/issues/266)), misaligned paste-back ([#338](https://github.com/TMElyralab/MuseTalk/issues/338)). The real-time path feathers twice as wide as the offline one ([PR #422](https://github.com/TMElyralab/MuseTalk/pull/422)). V
- 23.07 fps on an H100 in Lip Forcing's table, compared with 72 fps on a 4090 in LiveTalking's. The pipelines differ. V ([Lip Forcing paper](https://arxiv.org/html/2606.11180), [LiveTalking](https://github.com/lipku/LiveTalking))

**LatentSync 1.6** (ByteDance). [Repo](https://github.com/bytedance/LatentSync). Apache-2.0 code, openrail++ weights, 6,376 stars, pushed 2025-06-20 (dormant). V
- 512 px, Whisper-tiny, SyncNet + TREPA + LPIPS losses, 20–50 steps, about 18 GB. V (research pass, README)
- 3.23 fps on an H100 ([Lip Forcing Table 1](https://arxiv.org/html/2606.11180)); about 1.1–1.6 s per frame on an RTX 5070 Ti ([#365](https://github.com/bytedance/LatentSync/issues/365)). Not real-time. V
- The paper names the "shortcut learning problem": the model copies the mouth from visual input instead of learning it from audio. V ([arXiv 2412.09262](https://arxiv.org/abs/2412.09262))
- Issues: teeth smear ([#375](https://github.com/bytedance/LatentSync/issues/375)); a fine-tuned VAE decoder for teeth ([PR #364](https://github.com/bytedance/LatentSync/pull/364)); blurry lips after fine-tuning on 25 h of one language ([#247](https://github.com/bytedance/LatentSync/issues/247)). V
- It is the base of the one-character lip-reader paper in [§3.4](#34-papers-without-usable-code-2025-h2-and-2026).

**KeySync** ([repo](https://github.com/antonibigata/keysync)). Apache-2.0, 409 stars, pushed 2026-01-23. Offline keyframe-and-interpolate diffusion. Issues "Distorted Color" ([#29](https://github.com/antonibigata/keysync/issues/29)) and identity loss ([#35](https://github.com/antonibigata/keysync/issues/35)). It introduced the LipLeak metric ([arXiv 2505.00497](https://arxiv.org/abs/2505.00497)). V

**Wav2Lip family.**
- [Wav2Lip](https://github.com/Rudrabha/Wav2Lip): 13,306 stars, pushed 2025-06-22. No licence file is detected; the open model is non-commercial (LRS2). The README now advertises a paid version. V
  - 479.6 fps on an H100, and Sync-C 8.56, above the ground truth's 7.95 ([Lip Forcing Table 1](https://arxiv.org/html/2606.11180)). A high Sync-C does not mean a good mouth. I
  - Box around the mouth ([#415](https://github.com/Rudrabha/Wav2Lip/issues/415)). V
- [wav2lip_288x288](https://github.com/primepake/wav2lip_288x288): MIT, 649 stars, pushed 2025-08-13. 288/384/512 px variants with a training pipeline. V
- Easy-Wav2Lip: archived 2025-01-28. Feathered, mouth-tracked mask. V ([repo](https://github.com/anothermartz/Easy-Wav2Lip))

### 3.3 Small per-identity 2D models (trained on one character)

These are built for "one known identity" and are very fast. They are pixel-space, so there is no VAE colour shift. They are low-resolution and soft. I (from architecture and issues)

| Project | Licence | Last push, stars | Data, speed | Known problems |
|---|---|---|---|---|
| [Ultralight-Digital-Human](https://github.com/anliyuan/Ultralight-Digital-Human) | README badge says Apache 2.0; no LICENSE file in the root. V | 2026-07-22, 2,692 | 3–5 min of video; under 10 ms per frame with ONNX on a 2080-class GPU. V | Blurry square around the mouth ([#102](https://github.com/anliyuan/Ultralight-Digital-Human/issues/102)); mouth won't open, teeth blurry on full-body footage ([#169](https://github.com/anliyuan/Ultralight-Digital-Human/issues/169)); jitter ([#54](https://github.com/anliyuan/Ultralight-Digital-Human/issues/54)). V |
| [FeatherTalk](https://github.com/anliyuan/FeatherTalk) | Apache-2.0 | 2026-10-12, 150 | 144 px, 5.46M parameters; distilled HuBERT trained on Chinese only; no streaming yet. V | ? |
| [SyncTalk_2D](https://github.com/ZiqiaoPeng/SyncTalk_2D) | None found | 2025-06-26, 142 | Ultralight fork at 328 px; 5 min of video, about 5 h of training. V | ? |
| [DH_live](https://github.com/kleinlee/DH_live) | MIT code (README); weights unclear; commercial web use needs authorisation. V | 2026-08-16, 2,255 | mini2.0: 52 Mflops per frame, CPU or browser, one video, no training. V | ? |
| [NanoAvatar](https://huggingface.co/wpydcr/NanoAvatar) | Lip-sync model CC BY-NC 4.0; HuBERT MIT. V | ? | 256 px face, composited at source resolution; 224 fps (333 quantised) on a 4090, 18–37 ms first frame. V | Per-identity training not stated. ? |

### 3.4 Papers without usable code (2025-H2 and 2026)

| Paper | What matters for us | Code |
|---|---|---|
| **Lip-reader-supervised LatentSync for one character**, [2612.05183](https://arxiv.org/abs/2612.05183) (2026-12-03) | Fine-tunes LatentSync 1.6 on one MetaHuman character with an automatic lip reader (auto_avsr) as the loss. Word error rate of a second reader (AV-HuBERT): plain render 78%, stock LatentSync 67%, a control without the lip-reading term 77%, final system 32%. The author reports that lip readers are blind to flicker, twitch, lack of expression and a smudged mouth interior. They fixed the twitch with temporal smoothing of face alignment. Total cost: 73 USD of rented GPU time. V | "On request". V |
| **EfficientSync**, [2608.18832](https://arxiv.org/abs/2608.18832) | Deformation-based: mixes real reference textures instead of hallucinating teeth. 166 fps on "a single GPU" (unnamed). V | Demo page only. V |
| **LiveSync**, [2610.23558](https://arxiv.org/abs/2610.23558) | Self-training on filtered cross-audio pseudo-pairs, single-pass GAN, "low latency" with no numbers. V | None. V |
| **Emo-LiveSync**, [2611.09074](https://arxiv.org/abs/2611.09074) | LivePortrait motion space; claims real-time. V (research pass) | None. V |
| **UniSync**, [2603.03882](https://arxiv.org/abs/2603.03882) | Says mask-based methods cause "local color discrepancies". Fix: mask-free, pose-anchored training, then mask-based blending at inference. V | None. V |
| **PVSync**, [2610.09223](https://arxiv.org/abs/2610.09223) | Viseme-level sync expert co-authored by FlashLips' last author. Rankings correlate 0.83 with humans, against 0.34 for LSE-C. V | "Upon acceptance". V |
| SyncAnyone, RGOR "Beyond Lip Sync" ([2609.38019](https://arxiv.org/abs/2609.38019)), OmniSync, StableDub, SayAnything, EditYourself | RGOR: HD mouth patches that bypass the VAE. OmniSync: only through Kling's app. V (research pass) | None. V |
| SyncEdit ([2603.09084](https://arxiv.org/abs/2603.09084)), JUST-DUB-IT (LTX-2.3 22B LoRA), HighSync ([repo](https://github.com/saeed5959/high_sync), MIT) | Offline or iterative; not real-time. V (research pass) | Yes, but offline |

### 3.5 Older editors (not suitable)

All are offline, stale, or low-resolution. V (research pass; repo facts from the API)
- [VideoReTalking](https://github.com/OpenTalker/video-retalking): Apache-2.0, last push 2024-08. 45–60 min for a 25 s clip ([#172](https://github.com/OpenTalker/video-retalking/issues/172)).
- DINet: no licence, last push 2023-09, DeepSpeech features, 256 px.
- IP_LAP: Apache-2.0, last push 2024-01.
- TalkLip: no licence, last push 2023-11. Uses an AV-HuBERT lip-reading loss.
- Diff2Lip: CC BY-NC 4.0.
- StyleSync: weights "suspended".
- JoyGen: Apache-2.0, 256 px, mouth driven by a 3D depth map.

---

## 4. Per-identity 3D heads (NeRF and Gaussian splatting)

These are built for one identity and render fast. **They do not fit a character that moves, changes pose and appears in different scenes.** Every classic method trains on 1–5 min of static-camera, fixed-light video. The torso and background are pasted from training frames. Large head rotations and lighting changes are stated limitations. V (sources per row). They also show both of our symptoms: blurry teeth and muted mouths, and colour problems on the neck.

| Method | Repo, licence, last push, stars | Speed and training (V) | Fit and known problems (V) |
|---|---|---|---|
| AD-NeRF | [repo](https://github.com/YudongGuo/AD-NeRF), MIT, 2023-10, 1,069 | 0.11 fps on 3080 Ti, 18.7 h ([TalkingGaussian table](https://arxiv.org/html/2404.15264)) | Historical baseline. |
| RAD-NeRF | [repo](https://github.com/ashawkey/RAD-NeRF), MIT, 2024-04, 923 | 40 fps on V100 (README) | Live mic mode (`--asr`); background is a static image. |
| ER-NeRF | [repo](https://github.com/Fictionarry/ER-NeRF), MIT, 2025-03, 1,266 | 31.2 fps on 3080 Ti, 2.1 h | Still a LiveTalking backend in its README. Lips barely move on custom data ([#16](https://github.com/Fictionarry/ER-NeRF/issues/16)); mouth blurry while the face is sharp ([#162](https://github.com/Fictionarry/ER-NeRF/issues/162)). |
| GeneFace++ | [repo](https://github.com/yerfor/GeneFacePlusPlus), MIT, 2024-10, 1,806 | About 23.5 fps on 3090 Ti (paper) | Can't reach 45 fps on a 3090 ([#203](https://github.com/yerfor/GeneFacePlusPlus/issues/203)); head wobbles against the raw video ([#175](https://github.com/yerfor/GeneFacePlusPlus/issues/175)); mouth half-open ([#44](https://github.com/yerfor/GeneFacePlusPlus/issues/44)). |
| SyncTalk | [repo](https://github.com/ZiqiaoPeng/SyncTalk), CC BY-NC 4.0, 2025-09, 1,622 | 50–52 fps on 3090, about 2 h ([paper](https://arxiv.org/html/2311.17590)) | Sync-trained AVE audio encoder. Blurry teeth ([#209](https://github.com/ZiqiaoPeng/SyncTalk/issues/209)); background colour on face and neck ([#200](https://github.com/ZiqiaoPeng/SyncTalk/issues/200), [#227](https://github.com/ZiqiaoPeng/SyncTalk/issues/227)); misaligned past the training clip length ([#158](https://github.com/ZiqiaoPeng/SyncTalk/issues/158)); AVE not in the live GUI ([#172](https://github.com/ZiqiaoPeng/SyncTalk/issues/172)). |
| SyncTalk++ | No code; the SyncTalk README points to SyncTalk_2D | 101.2 fps on 4090, 1.5 h ([arXiv 2506.14742](https://arxiv.org/html/2506.14742)) | Torso Restorer: a small U-Net inpaints a 15 px seam band. VQ codebook maps out-of-range expressions into the target's range. Static camera. |
| TalkingGaussian | [repo](https://github.com/Fictionarry/TalkingGaussian), no licence ("research only"), 2025-03, 386 | 108 fps on 3080 Ti, 0.5 h ([paper](https://arxiv.org/html/2404.15264)) | Separate inside-mouth branch. Lips barely moving ([#38](https://github.com/Fictionarry/TalkingGaussian/issues/38)); teeth artefacts ([#43](https://github.com/Fictionarry/TalkingGaussian/issues/43)); about 32 GB RAM per 5k frames. |
| GaussianTalker | [repo](https://github.com/cvlab-kaist/GaussianTalker), Inria non-commercial, 2025-10, 419 | Up to 120 fps ([arXiv 2404.16012](https://arxiv.org/abs/2404.16012)) | Neck flicker, because torso and background come from training frames ([#18](https://github.com/cvlab-kaist/GaussianTalker/issues/18)); lips move in silence ([#50](https://github.com/cvlab-kaist/GaussianTalker/issues/50)). |
| InsTaG | [repo](https://github.com/Fictionarry/InsTaG), no licence, 2025-07, 179 | 82.5 fps on 3080 Ti; adapts in 13 min from 5 s ([paper](https://arxiv.org/html/2502.20387)) | Authors: lighting changes and occlusion are "more challenging". |
| MimicTalk | [repo](https://github.com/yerfor/MimicTalk), MIT, 2024-10, 829 | 8.2 fps | Style copied from a reference clip; not real-time. |

**2025-H2 and 2026 work in this family.** None has a usable per-identity, real-time, audio-driven release.
- [EmoTaG](https://github.com/jamesdemon923/EmoTaG) (CVPR 2026): InsTaG plus FLAME; Whisper or wav2vec2 audio. Licence and fps ?.
- [PD-GS](https://arxiv.org/abs/2608.05218) (ACM MM 2026, no code): names regression to averaged mouth shapes as the cause of "leaky" mouths. Fix: gated phoneme tokens from ASR and forced alignment. V
- GaussianHeadTalk ([2512.10939](https://arxiv.org/abs/2512.10939)): no code. V
- GGTalker ([2506.21513](https://arxiv.org/abs/2506.21513)): repo returns 404. V
- Others: GaussianEmoTalker, EmoZone-Talker, SDTalk, Splat-Portrait, UniGAHA, VASA-3D. V (research pass)
- Relightable heads would matter for "different scenes", but none is audio-driven with code: HRAvatar, GSHeadRelight ([2610.30619](https://arxiv.org/abs/2610.30619)), LuxAvatar ([2611.34940](https://arxiv.org/abs/2611.34940), 2026-11-25; only the title was checked). ?

**FLAME or blendshape heads with an audio front end.**
- [Fallingwater](https://github.com/xg-chu/Fallingwater) ([arXiv 2604.23692](https://arxiv.org/html/2604.23692v2)): causal audio-to-FLAME motion with zero look-ahead, personalised by retrieving style from the target's own clips. V
  - Mimi audio; 40.3 fps and 104.8 ms end to end, including 80 ms of audio, on an H100. Allowing 5 frames of look-ahead raises Sync from 0.509 to 0.625. V
  - Repo created 2026-12-01, 3 stars, no licence. "Bring your own model weights." V
- [LAM](https://github.com/aigc3d/LAM) and [LAM_Audio2Expression](https://github.com/aigc3d/LAM_Audio2Expression) (Apache-2.0 code; the weights licence was not read, ?): a Gaussian head from one image, 562.9 fps on an A100, driven by streaming ARKit-style expressions. Head only. V
- [ARTalk](https://github.com/xg-chu/ARTalk) (MIT, pushed 2026-09-16): HuBERT to FLAME in 4 s windows, so seconds of latency unless shortened. V/I
- [GaussianAvatars](https://github.com/ShenhanQian/GaussianAvatars): CC-BY-NC-SA plus a Toyota clause. V

**Verdict.** Render speed is not the problem. The static-scene assumption is. The useful parts are methods: sync-trained audio features (AVE), discrete articulation tokens, a separate inside-mouth branch, and seam inpainting.

---

## 5. Audio-driven portrait animation

These generate the whole head, or the whole frame, from one image. There is no mouth seam. Most lose the character's own body and scene motion. The exceptions are LivePortrait-style models with a video-source mode (Ditto, IMTalker, Talk Like You).

### 5.1 Real-time on one consumer GPU, weights released

**SoulX-FlashHead** (Soul AI Lab). [Repo](https://github.com/Soul-AILab/SoulX-FlashHead), [arXiv 2602.07449](https://arxiv.org/abs/2602.07449). Shortlisted; core facts in §1.
- Lite: 96 fps on one 4090, or three 25 fps streams. Pro: 10.8 fps on a 4090; real-time on two 5090s with SageAttention. Since 2026-11-30, Pro runs on one 5090 "with only a slight loss in visual quality". V ([README](https://github.com/Soul-AILab/SoulX-FlashHead))
- Streaming: an 8 s cached wav2vec context, distilled with DMD plus Self Forcing++. The paper says it targets the face and head; large body motion is a weakness. V ([paper](https://arxiv.org/html/2602.07449))
- The "pretrained checkpoint" is still listed as coming soon. The VividHead dataset (782 h) is released. V
- Live-streaming desync of 1–2 s with three streams on a 5090 ([#83](https://github.com/Soul-AILab/SoulX-FlashHead/issues/83)); under 20 fps on two 5090s ([#27](https://github.com/Soul-AILab/SoulX-FlashHead/issues/27)). Video-to-video requests ([#25](https://github.com/Soul-AILab/SoulX-FlashHead/issues/25), [#62](https://github.com/Soul-AILab/SoulX-FlashHead/issues/62)) are open. V

**LeapTalk.** [Repo](https://github.com/zhangrongxiang/LeapTalk), [arXiv 2608.00079](https://arxiv.org/html/2608.00079). Apache-2.0, 216 stars, pushed 2026-10-29. V
- "Bridge Forcing": Brownian-bridge distillation anchored to the reference image, plus audio CFG. 1 network evaluation per chunk. It is a LoRA on FlashHead, and `train.sh` is included. V
- Lite reaches 200 fps on an H200, or 104.7 fps on an A100 at 512 px with 0.27 s per chunk. Pro: 55 fps. 256 px: 476 fps on an A100. V
- HDTF Sync-C: Lite 8.14, Pro 8.38, FlashHead 8.07. The protocol differs from FlashHead's own paper, so the numbers are not comparable with it. V
- Limitations: TAEHV blurs lips at 1 step, and too much audio CFG makes motion unnatural. V

**Ditto** (Ant Group, ACM MM 2025). [Repo](https://github.com/antgroup/ditto-talkinghead). Shortlisted; core facts in §1.
- HuBERT audio, exported as a streaming ONNX with a fixed KV cache; TensorRT engines; real-time factor 0.635 on an A100 with 10 steps. V ([README](https://github.com/antgroup/ditto-talkinghead), [paper](https://arxiv.org/html/2411.19509))
- Expression deltas barely move the lips ([#90](https://github.com/antgroup/ditto-talkinghead/issues/90)). Maintainers have "limited experience" with RTX cards ([#87](https://github.com/antgroup/ditto-talkinghead/issues/87)). V (research pass)

**Talk Like You.** [Repo](https://github.com/BQ-Wang0511/TalkLikeYou), [arXiv 2610.06658](https://arxiv.org/abs/2610.06658). MIT code, 49 stars, pushed 2026-10-07; weights on HF `doubi-killer/TalkLikeYou` (licence ?). V
- Imitates a speaker's lip "habits" from a reference video of at least 100 frames. V
- Image input uses Ditto for head pose. Video input keeps the video's own head pose. A `--neutral` option normalises the source mouth so teeth stay consistent. V (README)
- The streaming demo reaches 30+ fps on an RTX 3090 with under 4 GB. V

**IMTalker.** [Repo](https://github.com/bigai-nlco/IMTalker). Apache-2.0, 202 stars, pushed 2025-12-23. V
- 42 fps audio-driven and 40 fps video-driven on an RTX 4090 at 512 px. Training code is released. V ([README](https://github.com/bigai-nlco/IMTalker))
- Head only, best with English audio. Complex backgrounds can cause jitter (research pass). Streaming is not mentioned. ?

**AVTR-1** (Avaturn Live). [Repo](https://github.com/avaturn-live/avtr-1), [arXiv 2609.22913](https://arxiv.org/abs/2609.22913). 582 stars, pushed 2026-11-19. V
- Portrait image plus two audio streams (speaker and listener). A 153M autoregressive flow-matching motion generator with a LivePortrait-based renderer (ONNX/TensorRT). V ([README](https://github.com/avaturn-live/avtr-1))
- 5-frame chunks (200 ms). Latency per chunk: L40 84 ms, A100 91 ms, RTX 4060 Ti 166 ms (1.2× real time), RTX 4060 232 ms (0.86×). V
- Licences are mixed. Model weights: Community License, commercial use below 10M USD revenue. Renderer and streamer: PolyForm Noncommercial. InsightFace: non-commercial. V
- Image input only; no training code listed. ?

**AvatarForcing** (Kling). [Repo](https://github.com/KlingAIResearch/AvatarForcing), [arXiv 2603.14331](https://arxiv.org/html/2603.14331). The README says Apache-2.0; the API reports NOASSERTION. Pushed 2026-05-09. V
- 1-step streaming on Wan2.1-1.3B: 832×480 at 25 fps, 34 ms per frame on "a single GPU" (unnamed). End-to-end delay 0.51 s, of which 0.48 s is audio look-ahead. Image-to-video only. V

### 5.2 Real-time only on data-centre GPUs, or not quite real-time

| Model | Reported speed | Notes |
|---|---|---|
| [AURA](https://github.com/kyutai-labs/aura) (Kyutai, [2611.26540](https://arxiv.org/abs/2611.26540), 2026-11) | 1.3B: 20.7 fps (16 fps playback) on an H100 with an optimised pipeline; about 16 fps with the reference code. 5B: 9.7 fps. V ([README](https://github.com/kyutai-labs/aura)) | Image to video. 4-step causal student; needs only the current chunk's audio. Weights non-commercial (CC BY-NC 4.0; Snap NC). V |
| [LiveAvatar](https://github.com/Alibaba-Quark/LiveAvatar) (Alibaba Quark, 14B) | 45 fps on 5× H800. V | About 4 s first-frame delay per TTS switch ([#36](https://github.com/Alibaba-Quark/LiveAvatar/issues/36)). Far from real-time on a 5090 ([#59](https://github.com/Alibaba-Quark/LiveAvatar/issues/59)). V |
| [SoulX-FlashTalk](https://github.com/Soul-AILab/SoulX-FlashTalk) (14B) | 32 fps on 8× H800; 0.87 s start. V | Out of memory on a 4090 ([#24](https://github.com/Soul-AILab/SoulX-FlashTalk/issues/24)). V |
| SoulX-LiveAct (18B) | 20 fps on 2× H100; 6 fps on one 5090. V ([HF](https://huggingface.co/Soul-AILab/LiveAct)) | |
| Avatar-Forever (LTX-2.3 22B), Hallo-Live, Omni-LiveAvatar | 27.2 fps on 1× H100; 20.4 fps on 2× H200; 19.57 fps on an H200. V (research pass) | Hallo-Live is text-driven, not audio-driven. |

### 5.3 Offline (quality references only)

- [InfiniteTalk / MultiTalk](https://github.com/MeiGen-AI/InfiniteTalk): Apache-2.0, 8,531 stars. Video-to-video dubbing at 480p/720p, 4–40 steps. Colour shift grows past about 1 minute (README). Minutes per step ([#67](https://github.com/MeiGen-AI/InfiniteTalk/issues/67)). V
- LongCat-Video-Avatar 1.6 (Meituan): RL post-training against "unstable lip coloration" and "exaggerated lip movements". Academic use only. V ([arXiv 2611.18822](https://arxiv.org/abs/2611.18822))
- Measured in LeapTalk's Table 1: OmniAvatar 0.18 fps, StableAvatar 0.42 fps, FantasyTalking 0.15 fps, Hallo3 0.30 fps, EchoMimic v1 0.52 fps. V ([LeapTalk paper](https://arxiv.org/html/2608.00079))
- Also offline:
  - Hallo4.
  - EchoMimicV3-Flash: 8 steps, 12 GB.
  - Sonic: CC BY-NC-SA.
  - FLOAT: CC BY-NC-ND, no training code; has emotion CFG.
  - KDTalker: CC-BY-NC.
  - JoyVASA: MIT; real-time is listed as future work.
  - Wan2.2-S2V: 80 GB or more.
  - V (research pass)
- [LivePortrait](https://github.com/KlingAIResearch/LivePortrait): 12.8 ms per frame on a 4090; video-to-video; no audio input. Teeth issues, e.g. [#565](https://github.com/KwaiVGI/LivePortrait/issues/565). [FasterLivePortrait](https://github.com/warmshao/FasterLivePortrait) (MIT): 30+ fps on a 3090 with TensorRT, with JoyVASA audio. V
- [PersonaLive](https://github.com/GVCLab/PersonaLive) (CVPR 2026, 4,305 stars): a streaming renderer driven by video, not audio. It could sit behind an audio-to-motion model. V/I

### 5.4 Papers without usable code

TalkingMachines (Character.AI, demo only), Knot Forcing (repo 404), JoyStreamer-Flash, MIDAS, X-Streamer, ChatAnyone (30 fps on a 4090, no code), MirrorMe, ARIG, READ, Teller, Takin-ADA, REST, EchoTorrent, Routed Forcing ([2609.30963](https://arxiv.org/abs/2609.30963)), TurboTalk, Decoupled Self-Forcing ([2609.10317](https://arxiv.org/abs/2609.10317)), StreamAvatar ([2512.22065](https://arxiv.org/abs/2512.22065)), DynaForcing ([2608.17707](https://arxiv.org/abs/2608.17707)), and FaceGAN ([2610.11070](https://arxiv.org/abs/2610.11070): a single-pass causal GAN for expression and pose, no numbers in the abstract). V (abstracts; research pass)

Closed, quality reference only: Runway Characters (57B, real-time, [2611.05642](https://arxiv.org/abs/2611.05642)); Tavus Phoenix-4 (claims under 600 ms, 1080p at 40 fps); Simli. V/I

---

## 6. Streaming-avatar systems

Wrappers add WebRTC/RTMP, audio chunking and avatar caches around one of the models above. None ships colour transfer or Poisson blending. ?

| System | Repo facts | Underlying models | Speed, latency | Seam and quality evidence |
|---|---|---|---|---|
| **LiveTalking** (formerly metahuman-stream) | [repo](https://github.com/lipku/LiveTalking), Apache-2.0, 11,801 stars, pushed 2026-12-03. V | wav2lip, musetalk, ultralight modules in code; ER-NeRF only in the README. WebRTC, RTMP, virtual camera. V | wav2lip256: 60 fps on a 3060; MuseTalk: 72 fps on a 4090, 45 on a 3090. No latency figure. V | Wav2lip is pasted as a hard rectangle with no feather ([code](https://github.com/lipku/LiveTalking/blob/main/avatars/wav2lip_avatar.py)). Seam and lip-colour complaints ([#345](https://github.com/lipku/LiveTalking/issues/345), [#367](https://github.com/lipku/LiveTalking/issues/367), [#379](https://github.com/lipku/LiveTalking/issues/379)). Colour jump between generated and idle frames ([#240](https://github.com/lipku/LiveTalking/issues/240)). The owner says the better models are paid. V |
| **Mynah** | [repo](https://github.com/honwee/mynah), Apache-2.0, 341 stars, pushed 2026-10-24. V | Go WebRTC core plus a gRPC avatar worker; FlashHead, MuseTalk 1.5, a self-trained wav2lipLS. V | Measured on a 4090: MuseTalk 0.32–0.55 s from audio to first frame, 7.6 GB; FlashHead 0.79–0.90 s, 6.4 GB. V | FlashHead head pasted onto a half-body canvas. V |
| **OpenAvatarChat** | [repo](https://github.com/HumanAIGC-Engineering/OpenAvatarChat), Apache-2.0, 3,932 stars, pushed 2026-07-31. V | LiteAvatar, LAM, MuseTalk, FlashHead (v0.6.0). V | "Average response 2.2 s", including LLM and TTS. V | LiteAvatar has no custom-avatar training code ([lite-avatar #8](https://github.com/HumanAIGC/lite-avatar/issues/8)). V |
| **OpenTalking** | [repo](https://github.com/datascale-ai/opentalking), Apache-2.0, 3,462 stars, pushed 2026-09-04. V | QuickTalk, Wav2Lip, MuseTalk, FasterLivePortrait, FlashHead/FlashTalk. V | QuickTalk: about 35 fps at 720×900 on a 3090. V | QuickTalk is a TorchScript file with no paper; licence unclear. V |
| **CyberVerse** | [repo](https://github.com/Lynpoint/CyberVerse), GPL-3.0, 2,132 stars, pushed 2026-11-30. V | FlashHead Pro, SoulX-LiveAct. V | FlashHead Pro: 512 px at 25+ fps on 2× 5090; 464 px at 20 fps on one. V | Avatars come from one photo. |
| **Linly-Talker-Stream** | [repo](https://github.com/Kedreamix/Linly-Talker-Stream), Apache-2.0, 157 stars, pushed 2026-09-05. V | wav2lip, musetalk, ernerf, talkinggaussian. V | No numbers. ? | Same colour jump with MuseTalk 1.5 on a 4090 ([volcengine](https://www.volcengine.com/article/123642)). V |
| **Duix-Avatar / HeyGem** | [repo](https://github.com/duixcom/Duix-Avatar), custom licence (free under 100k users or 10M USD), 16,639 stars, pushed 2026-04-21. V | DINetV1 at 256 px, WeNet audio. V ([#628](https://github.com/duixcom/Duix-Avatar/issues/628)) | Offline ("non-real-time"). V | Lip colour shift ([#274](https://github.com/duixcom/Duix-Avatar/issues/274)); lips too red ([#530](https://github.com/duixcom/Duix-Avatar/issues/530)); jitter ([#296](https://github.com/duixcom/Duix-Avatar/issues/296)). V |
| **Duix-Mobile** | [repo](https://github.com/duixcom/Duix-Mobile), 8.4k stars, pushed 2026-08-05. V | Small on-device model. | "<120 ms" in the README vs "<1.5 s" in the description. V | Custom avatars only through the vendor; training not open. V |
| **NVIDIA Audio2Face-3D** | [hub](https://github.com/NVIDIA/Audio2Face-3D); [SDK](https://github.com/NVIDIA/Audio2Face-3D-SDK) MIT; [training framework](https://github.com/NVIDIA/Audio2Face-3D-Training-Framework) Apache-2.0 (pushed 2025-10-15); models under the NVIDIA Open Model License, which allows commercial use. V | Audio to skin, jaw, **tongue** and eyes, solved to ARKit blendshapes in 0.3 ms. v2.3 is a per-actor regression; v3.0 is diffusion. V ([paper](https://arxiv.org/html/2508.16401v1)) | On a 4090 with TensorRT: v2.3 453 fps, v3.0 3,269 fps. v2.3 uses a 0.52 s audio window with no dependence on past or future poses. v3.0 uses a 1 s window with 0.5 s stride, which implies about 0.25 s of look-ahead (I). V | A renderer is up to you. No open photoreal 2D renderer driven by it was found. ? Trainable on your own data: 50–70 sentences per actor, about 30–40 min on an A6000. V. Mouth-gain controls: `lowerFaceStrength`, `lipOpenOffset`, per-blendshape multipliers. V ([docs](https://docs.nvidia.com/ace/audio2face-3d-microservice/2.0/text/deployment/container-config.html)) |
| Others | Fay (GPL-3.0, agent framework, no model); VideoChat (MIT, MuseTalk, about 3 s first packet on an A100); bitHuman (open plugin, proprietary avatars); Unreal MetaHuman audio Live Link (3D render, no latency figures); ComfyStream (frame loop only); a ComfyUI "talkinghead" node (a Ditto distillation, about 25 fps on an RTX 3050 Ti laptop). V (research pass) | | | |

---

## 7. Methods worth borrowing

Each item says which symptom or stage of flash-lips it targets. "Fit" notes are inferences (I) unless marked.

### 7.1 Colour seam

1. **Post-hoc LAB harmonisation from skin anchors (VidDub).** V ([code](https://github.com/LAW1223/VidDub/blob/main/viddub/full_context/color_harmonization.py))
   - Convert source and generated crops to LAB.
   - Pick anchor pixels on the cheeks and the upper part of the edit mask, away from the mouth. Ignore pixels with L outside 35–235.
   - Per frame, take the median of source minus generated over the anchors. Smooth over 9 frames and clip it to (18, 20, 20).
   - Spread a low-frequency correction field with a 24 px Gaussian, normalised over skin outside the edit.
   - Apply it at 0.90 strength on chroma and 0.35 on luminance. Feather 18 px with smoothstep.

   Fit: it needs no retraining and runs per frame. The 9-frame centred median adds 4 frames of latency; a causal EMA or trailing median removes that. I
2. **LAB statistics matching plus border-latent replacement (TBDub).** Match the generated crop's LAB statistics to the reference crop. Replace the outer latent ring with the source latents before decoding. V ([inference.py](https://github.com/TaoLiveAIGC/TBDub/blob/master/inference.py)). Fit: the latent-border trick applies directly to flash-lips' `z_masked + Δz` output. I
3. **Identical relighting of input and target during training (X-Dub).** V ([paper App. B.4](https://arxiv.org/html/2512.25066)). Fit: flash-lips jitters colour only on the lips-encoder input, which keeps z_lips colour-free. X-Dub's augmentation is different: it changes the light of the input frame and the target together, so the editor learns to take light from the frame it edits, not from the reference. I
4. **Mask-free training with latent injection at inference (UniSync).** Overwrite non-mouth latents with source latents, then blend in pixel space with a dilated, blurred mask. V ([abstract](https://arxiv.org/abs/2603.03882); details from the research pass)
5. **Where the seam sits.**
   - MuseTalk keeps only the lower half of a face-parsing mask, composites in a crop 1.5× larger, and blurs the mask by about 0.1× the crop width. The seam lands on cheek and neck, far from the lips. V ([blending.py](https://github.com/TMElyralab/MuseTalk/blob/main/musetalk/utils/blending.py))
   - SyncTalk++ and GGTalker train a small inpainter for a fixed band around the seam. V
   - FlashHead pastes a whole head at the hair and neck line. V
6. **Never switch between generated and original frames.** LiveTalking #240 and the Linly-Talker-Stream report both come from the switch at the end of speech. V. Run the editor on silence too, or crossfade over 8–10 frames (TalkAlive's "seamlock"). V/I
7. **The symptom is shared with other VAE-latent mouth editors.** MuseTalk users report a tone mismatch between upper and lower face after their own training ([#81](https://github.com/TMElyralab/MuseTalk/issues/81)). A 2026 Q&A reports a darker, less saturated mouth with MuseTalk 1.5; a single LAB match over the whole region did not fix it, because open and closed mouths have different statistics ([volcengine](https://www.volcengine.com/article/123642)). V. Fit: match colour on a skin ring only (item 1), never on the mouth interior. I
8. **Keep a full-quality decoder for the mouth.** Tiny or high-compression VAEs blur teeth and lips: FlashHead Lite's LTX VAE ([#21](https://github.com/Soul-AILab/SoulX-FlashHead/issues/21)), LeapTalk's TAEHV at 1 step. V. flash-lips decodes with the full SDXL VAE. Keep it. I

### 7.2 Expressiveness (muted mouth)

1. **Replacement-aware cross-audio supervision (VidDub).** When audio is swapped, mask out the source-mouth reconstruction loss and let a sync loss supervise the mouth. V ([abstract](https://arxiv.org/abs/2611.03404)). Fit: flash-lips Stage 1 is driven by z_lips, not audio, so this belongs in Stage 2, or in an end-to-end fine-tune of Stage 2 plus the editor. I
2. **Stop the reference from supplying the mouth.**
   - ComplexSync trains its sync stream with one random reference frame. Without it, the teeth copy the reference teeth. V
   - DynaForcing perturbs the reference image so motion must come from audio. V ([abstract](https://arxiv.org/abs/2608.17707))
   - LatentSync names this "shortcut learning". V

   Fit: flash-lips' curated reference pool includes mouth-open frames. Check how often the editor copies the reference mouth rather than following z_lips. This is a question for RS-03. I
3. **Regression and distillation pull toward the mean.**
   - PD-GS blames a regression objective for averaging brief mouth events. V
   - DynaForcing blames DMD's reverse KL for "dynamic collapse" toward static motion. Its fixes: anchor rollouts to ground truth, add a motion reward, perturb the reference. Sync-C went from 7.03 to 7.68 and Dyn-Deg from 0.31 to 0.73. V
   - Discrete tokens help: phoneme tokens (PD-GS), and VQ codebooks (SyncTalk++, ARTalk). V
4. **Sync and lip-reading losses on the output.**
   - SyncNet loss: MuseTalk (λ = 0.05), LatentSync, X-Dub's lip expert. V
   - SyncNet reward with capped strength: Lip Forcing. V
   - Lip-reader loss for one character: [2612.05183](https://arxiv.org/abs/2612.05183) cut AV-HuBERT word error rate from 67% to 32% on a single MetaHuman, for 73 USD of GPU time. V

   Caveat: readers and SyncNet miss visual defects, and Wav2Lip's Sync-C beats ground truth. Use them as losses, not as the only metric. V/I
5. **Pick checkpoints by a sync score, not by loss.** In a Ditto fine-tuning reproduction, loss went to 0.002–0.003 while SyncNet confidence collapsed from 8.7 to under 5. V ([#83](https://github.com/antgroup/ditto-talkinghead/issues/83))
6. **Explicit mouth gain.** Audio2Face-3D exposes `lowerFaceStrength`, `lipOpenOffset` and per-blendshape multipliers. V. Fit: a similar gain on the jaw and mouth channels of the 52-D blendshape input is a cheap test of whether the editor can open the mouth wider than the training data's average. I
7. **The mask boundary limits opening.** MuseTalk's `bbox_shift` moves the upper edge of the mask and directly changes how far the mouth opens. V. Fit: check that flash-lips' mouth mask covers the chin at full jaw-open. I
8. **Speaker style.** Talk Like You conditions on a reference clip of the speaker's lip "habits". Fallingwater retrieves style from the target's own clips. V. Fit: relevant when "different speakers" drive the same character. I

### 7.3 Audio features and streaming (Stage 2)

- Every shortlisted model uses a pretrained speech encoder: Whisper-tiny (ComplexSync, MuseTalk), wav2vec2 (Lip Forcing, FlashHead), HuBERT (Ditto, TBDub). None uses raw mel features. V
- Mel features carry more speaker identity than these encoders, so a mel + TCN Stage 2 trained on one voice is likely to generalise worse to other speakers. I
- Streaming recipes, with their costs:
  - Ditto: HuBERT exported with a fixed KV cache (`hubert_streaming_fix_kv.onnx`). V
  - FlashHead: an 8 s cached context with multi-layer features. V
  - Audio2Face-3D v2.3: a 0.52 s window. V
  - AURA: the current chunk only. V
  - AvatarForcing: 0.48 s of look-ahead. V
  - Fallingwater: zero look-ahead, with a measured sync cost (0.625 with 5 frames of look-ahead, 0.509 with none). V
- SyncTalk's AVE encoder is trained for audio-to-lips rather than audio-to-text. It gives the best sync in InsTaG's few-shot tests, but can jitter. V

### 7.4 One-step distillation

flash-lips is one-step by construction: reconstruction, not diffusion. These recipes matter only if a diffusion editor replaces it. I
- ComplexSync: one-step SDS/ADD-style distillation with an EMA anchor. V
- Lip Forcing: Sync-Window DMD plus a SyncNet reward, over a causal sliding window (1 sink + 6 latent frames). V
- VidDub: matched trajectory regression, then DMD, to 2 steps. V
- LeapTalk: a Brownian bridge anchored to the reference, for 1 step. V
- AvatarForcing: ODE initialisation, then DMD, to 1 step. V
- DynaForcing: the warning about dynamic collapse ([§7.2](#72-expressiveness-muted-mouth)). V

### 7.5 Temporal stability

- Smooth the per-frame face alignment. It fixed a "twitch" in [2612.05183](https://arxiv.org/abs/2612.05183). V
- Short segments with motion-frame bridges against colour drift: X-Dub uses 25 frames plus 5. V
- Overlap averaging between windows (ComplexSync stage 3). V
- A rolling KV cache that keeps the first chunk as an identity anchor (AURA). V
- LatentSync's TREPA temporal loss. V
- Predict low-dimensional motion parameters rather than pixels or Gaussians (EmoTaG, GaussianHeadTalk). V
- MuseTalk's per-frame generation is the stated cause of its jitter. V. flash-lips is also per-frame. I

---

## 8. Gaps

- **No open project covers the whole use case.** None combines video-to-video editing, streaming audio, 25 fps or more on a 4090/5090, per-identity training code and seam handling. ?
- **ComplexSync** does not name the GPU for its 72.73 fps. Its streaming behaviour is not stated. It has no training code. ?
- **Lip Forcing 1.3B** has no weights yet. Its speed on a 4090/5090 is unknown. ?
- **No consumer-GPU numbers for the 2026 V2V editors.** VidDub and TBDub were timed on H20s; most others on H100/H200s. ?
- **No shared measure of mouth expressiveness.** Nobody reports mouth-opening amplitude against ground truth. Sync-C is unreliable: LSE-C correlates 0.34 with human rankings (PVSync), and Wav2Lip scores above ground truth. PVSync's code is not out. V/?
- **No streaming wrapper ships colour correction.** VidDub's and TBDub's are offline. A causal version has not been tested. ?
- **Scene and lighting changes.** No per-identity head is audio-driven, released, and able to cope with them. The relightable heads (HRAvatar, GSHeadRelight, LuxAvatar) are not audio-driven or have no code. ?
- **Unclear licences:**
  - ComplexSync weights (ModelScope).
  - LeapTalk and Talk Like You weights.
  - Fallingwater (no licence).
  - LiveTalking's wav2lip weights.
  - QuickTalk.
  - The LAM weights licence (not read).
- **Not deeply checked:** three late-2026 items were found by title or abstract only: LuxAvatar, Emo-LiveSync and FaceGAN.
- **FlashLips' official code** is not released. See RS-01.
- **Nothing here was run.** Every speed and quality claim is the authors' or an issue reporter's.
