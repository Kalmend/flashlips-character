# Dataset: footage of one identity, with a quality bar (December 2026)

Output of [RS-04](tickets/RS-04-a-training-dataset-with-a-quality-bar/README.md).

| | |
|---|---|
| **Date** | 2026-12-07 |
| **Status** | Research only. Nothing is decided |
| **Ticket** | [RS-04](tickets/RS-04-a-training-dataset-with-a-quality-bar/README.md) |
| **Sources** | The repo at `main` @ `ef8f068` (read only). arXiv HTML papers and PDFs; GitHub READMEs, code and the GitHub API (licence SPDX, stars, `pushed_at`); Hugging Face dataset cards; project and archive pages; licence pages of the US White House archives, NASA, DVIDS and the European Parliament. Links were checked on 2026-12-07 with HTTP HEAD and byte-range requests and YouTube oEmbed. Nothing was downloaded except file headers (about 1 MB of one archive MP4, to read its resolution) and one paper PDF. |

## How to read this

- **V**: verified in a primary source on 2026-12-07. The link is next to the claim, or in the row or block it sits in.
- **I**: inferred. The basis is stated.
- **?**: not found.
- "Self-driven" means the test frames are driven by their own audio, so a ground-truth video exists. "Cross-driven" means other audio drives the test frames, so only sync scores can be computed.
- Sync-C and LSE-C are the same SyncNet confidence score. Higher is better. Sync-D / Sync-E / LSE-D is the matching distance. Lower is better.
- "Downloadable today" means the link answered on 2026-12-07. For YouTube lists it means the oEmbed endpoint returned 200 (public and embeddable). That does not prove a downloader will work.

---

## 1. Recommendation

**First choice: Obama.** Train on the White House weekly addresses. Measure on the AD-NeRF `Obama` clip.
- It is the only identity that has both a published bar on a fixed clip that includes a 2D mouth editor (Wav2Lip, in [RAD-NeRF Table 1](https://ar5iv.labs.arxiv.org/html/2211.12368)) and hours of extra footage: about 300 addresses (17 h, 2009–2016), HD, public domain, all 301 listed YouTube IDs alive, and the archive still serves HD MP4s (the one checked is 1080p). V
- Weak points: one "serious and direct" register, so little emotion; 29.97 fps (re-encode to 25); no second speaker in the footage; a political figure, so research use only, no public demo. V/I
- **Bar.** Self-driven, last 1/11 of `Obama.mp4` (728 frames, 29.1 s, 450×450, 25 fps). Ground truth Sync 8.448. Wav2Lip: PSNR 30.94, LPIPS 0.0639, LMD 3.318, Sync 7.756. RAD-NeRF: 34.00 / 0.0387 / 2.696 / 6.664. V. Cross-driven numbers are in [§4.1](#41-obama-per-clip).
- **Eval code.** Wav2Lip's `evaluation/` with syncnet_python (MIT) for LSE-C/D. TalkingGaussian's `metrics.py` for PSNR, LPIPS and LMD. KeySync's `lipscore.py` (Apache-2.0) for LipScore. Sync-C does not carry across papers, so recompute ground truth and run Wav2Lip, MuseTalk 1.5 and LatentSync 1.6 on the same frames. V/I
- **Split.** (a) Protocol run: frames 0–7,271 train, 7,272–7,999 test. Cut them into two files before `prepare_character`, so the random frame split cannot leak test frames. (b) Use-case run: add the addresses, hold out 20% of whole addresses, and exclude any address that is a test clip. I
- **Runner-up: May** (GeneFace / SyncTalk clip, 243 s, 512×512, 25 fps). It has the most published numbers and "large lip movements". The test set is the last 553 frames. But it is only 4 minutes, with no licensed extra footage. Use it as a second benchmark, not as the training set. V/I
- **Add for expressiveness: one MEAD actor.** About 39 min per camera view, 8 emotions, 7 views, 1080p, the same sentences across actors for cross-driving. No per-identity bar and no dataset licence, so we set our own bar. V/I
- **Watch: DYNAMITE** ([2612.07516](https://arxiv.org/abs/2612.07516), 4 Dec 2026). 30 people × 27–39 min, 4K, natural head pose, a per-identity protocol with the usual metrics. Not released yet. V

### Comparison

| Candidate | One identity: footage | Video as distributed | Mouth and emotion variety | Pose and scene variety | Second speaker for cross-driving | Licence | Downloadable 2026-12-07 | Published bar on that identity |
|---|---|---|---|---|---|---|---|---|
| **Obama weekly addresses** + AD-NeRF `Obama` clip | ~17 h (300 × ~3 min) V | 1920×1080, 29.97 fps, 48 kHz, ~6.9 Mbps (archive MP4) V. Clip: 450², 25 fps V | Speech only, "serious and direct" V. Little emotion I | Head pose "changes significantly"; lighting and composition vary week to week; static camera per address V | None in the footage. Testset A/B audio in the papers (files not distributed ?) | US government work, not copyrighted V. Publicity rights still apply I | Yes: 301/301 IDs, archive MP4 HTTP 200, clip HTTP 200 V | **Yes, per clip**, incl. Wav2Lip (RAD-NeRF T1/T2, TalkingGaussian T2) V |
| **May** (GeneFace / SyncTalk) | 243 s V | 512², 25 fps V | "Large lip movements" V | Frontal, static camera, one scene V | Testset A/B audio (?) | No licence; YouTube channel footage V | Yes: GeneFace Drive, SyncTalk zip, HF mirrors V | **Yes, per clip** (SyncTalk README, TalkingGaussian T2); 2D editors only in averages V |
| Other NeRF clips: Macron, Lieu, Shaheen, Jae-in, Obama1, Obama2 | 218–571 s V | 450² or 512², 25 fps V | Shaheen "large lip movements"; Macron "mouth shape not obvious" V | Frontal, static V | As above | No licence V | Yes, GeneFace Drive V | Only in multi-clip averages V |
| **MEAD**, one actor | ~39 min per view V | 1920×1080 V | 8 emotions × 3 intensities, scripted V | 7 fixed views, one studio V | Yes: other actors read the same sentences I | No dataset licence (issue unanswered) V | 48 of 60 actors; Drive quota errors V | Only aggregate numbers (EVP) V |
| Lip2Wav, one speaker | ~20 h V | Not stated; 2 of 5 speakers look SD I | Lectures and chess commentary; low emotion I | Lecture setups; varies by speaker I | Other 4 speakers I | Code MIT; videos owned by creators I | 766/767 IDs alive V | Lip-to-speech only, not video V |
| HDTF, best identity | ~20.8 min over 3 videos; longest continuous segment ~8.3 min V (computed) | 720p/1080p YouTube V | Mostly speeches I | Frontal, mostly static I | Any other HDTF speaker I | README: CC BY 4.0; commercial question unanswered V | 358/368 IDs alive V | No per-identity bar. Many generic HDTF numbers V |
| DYNAMITE | 27–39 min each, 30 people V | 4096×3008, 30 fps, 12 cameras V | Unscripted conversation V | "Natural head pose and gaze", multi-view V | Facilitator speech removed V | Controlled research access V | **No**, not released V | Protocol yes; numbers for its own baselines V |
| GRID / TCD-TIMIT | ~19–50 min / ~30 min (lipspeakers) V/I | 720×576 / 1080p I | Fixed-grammar or read sentences, neutral V/I | Frontal, static V | Yes, other talkers V | CC BY 4.0 / research licence V | Yes / by account V | No ? |
| PATS, Speech2Gesture, TalkSHOW | ~7–14 h per speaker I | YouTube links or SMPL-X only V | Talk-show hosts, high emotion I | Camera cuts, small faces I | Yes I | CC BY-NC 2.0 / none / non-commercial V | Partly; S2G Drive 404, TalkSHOW videos deleted V | Gesture metrics only V |
| TalkVid, SpeakerVid-5M, OpenHumanVid, VividHead, TalkCuts | Seconds to ~10 min average per identity I | 512²–2160p V | Varied I | Varied I | Yes (SpeakerVid-5M dyadic pairs) V | Mostly non-commercial V | Mostly yes, some gated V | No V |

---

## 2. What the pipeline needs

Read from `scripts/preprocessing/prepare_character.py`, `character_data_pipeline.py`, `audio_sequence_pipeline.py`, `face_extraction.py`, `precompute_latents.py`, `scripts/data/config.py`, `scripts/data/audio_predictor_dataset.py` and the README's Pipeline section. Nothing was run.

| Item | What the code does | Mark |
|---|---|---|
| Input | One video (`--video`), several (`--videos`) or a folder (`--video-dir`). Extensions: mp4, avi, mov, mkv, webm. The audio is read from the video file itself. All videos are appended into one character. | V |
| Frame rate | Target 25 fps (`DEFAULT_TARGET_FPS`). The code only drops frames: `frame_skip = max(1, round(original_fps / 25))`. So 25 fps stays 25, 50 becomes 25, but 29.97 or 30 fps stays at ~30 and 60 becomes 30. | V |
| Face | InsightFace `buffalo_l`, detector at 640×640, largest face, detection score ≥ 0.8. A 5-point similarity warp to a 256×256 crop with the eyes at (0.31, 0.35) and (0.69, 0.35) and the mouth corners at y = 0.75. 106 landmarks per frame. Frames without a face are dropped and their source index is kept. | V |
| Face size | The crop puts the eyes 0.38 × 256 ≈ 97 px apart. A source with at least ~100 px between the eyes needs no upscaling. At 1080p that is a face of roughly a fifth of the frame width or more. | I (from `CANONICAL_LANDMARKS_5_NORMALIZED`) |
| Latents | SDXL VAE on the 256×256 crop gives 4×32×32 latents, stored as fp16. | V |
| Audio | Mono, resampled to 16 kHz by librosa. 80-bin log-mel, n_fft 1024, hop 160 (100 Hz), aligned to frames. Raw waveform segments per frame for Stage 2. WebRTC VAD (aggressiveness 2) marks speech. | V |
| Stage 1 split | Random per frame, 85 / 10 / 5, seed 42. Adjacent frames land in train and in val/test, so val/test are not held out in time. | V (code) / I (consequence) |
| Stage 2 split | Sequences of at least 50 frames (2 s), cut at face-detection gaps and at silences longer than 10 frames, long ones cut near 150 frames. Whole sequences are shuffled into 85 / 10 / 5. | V |
| Reference pool | 200 frames, k-means on landmarks. | V |
| Paste-back | The per-frame affine transform is not saved. `get_inverse_transform` exists but nothing pastes the crop back into the frame. | V |

**How much footage the earlier run used.** The commit message of `713008c` says `blendshapes[19809]` refers to frame `000019809.png`, after "manual frame deletion" left 19,798 frames. That is about 19,800 frames, about 13.2 min at 25 fps. V (frame count), I (duration: the fps is not recorded). `extract_blendshapes.py` uses `--name long_character` as its example. I. The training configs do not mention data size. V

**Consequences for any dataset.**
- Re-encode every source to constant 25 fps before `prepare_character`. At 29.97 fps the pipeline silently runs at ~30 fps. I
- Do not feed 50 or 60 fps sources. With `frame_skip > 1`, `source_indices` count frames at the reduced rate, but `_extract_and_save_raw_audio` divides them by the original fps. The Stage 2 waveform then comes from the wrong time. The mel path is correct. V (confirmed in code: [BUG-16](../bugs/tickets/BUG-16-stage-2-audio-comes-from-the-wrong-time-when-frames-are-skipped/README.md))
- With several videos, `source_indices` of the next video start at the previous maximum + 1. The Stage 2 continuity check can then join the last frame of one video to the first frame of the next. Silence at the boundary usually cuts it again. I
- Stage 2 uses the first video's fps for all videos. V ([BUG-17](../bugs/tickets/BUG-17-the-frame-rate-is-neither-normalised-nor-tracked-per-video/README.md))
- For a fair test, cut the held-out segment into its own file and prepare it separately. The random Stage 1 split would otherwise put neighbouring frames in train. I
- Published 3D-head numbers are on full 450² or 512² frames. To compare, the editor's 256² crop must be pasted back, which needs the transform the pipeline does not store. I

---

## 3. Candidates in detail

### 3.1 Obama weekly addresses (Suwajanakorn et al. 2017)

- The paper used 300 addresses from 2009–2016, about 3 min each, 17 h in all, extracted at 30 fps (about 1.9 M frames). It held out 20% of addresses (3 h) for validation. V ([PDF](https://grail.cs.washington.edu/projects/AudioToObama/siggraph17_obama.pdf) §4)
- In the paper's words: "the video is online and public domain"; "the quality is high (HD), with the face region occupying a relatively large part of the frame"; "lighting and composition varies a bit from week to week, and his head pose changes significantly"; the persona adopts "a serious and direct tone". V (same PDF)
- **List.** [obama_addresses.txt](https://grail.cs.washington.edu/projects/AudioToObama/obama_addresses.txt) has 304 lines and 301 unique YouTube IDs. All 301 are alive on "The Obama White House" channel. V. Line 97 is `25GOnaY8ZCY`, the source of the LSP `Obama1` clip. V
- **Archive.** [obamawhitehouse.archives.gov/briefing-room/weekly-address](https://obamawhitehouse.archives.gov/briefing-room/weekly-address) is alive, about 440 entries. V. The MP4s are still served. `/videos/2017/January/20170114_Weekly_Address_HD.mp4` returns HTTP 200, 191.9 MB. Its header says 1920×1080, 30000/1001 fps, 48 kHz audio, 223.9 s, so about 6.9 Mbps. V (header read)
- **Licence.** The [archive copyright page](https://obamawhitehouse.archives.gov/copyright): "Pursuant to federal law, government-produced materials appearing on this site are not copyright protected." Third-party content is CC BY 3.0. V. Copyright is not the only constraint: right of publicity, false endorsement and the Presidential Seal rules still apply to any product or public demo. I (legal reasoning, not verified)
- **Later uses.** ObamaNet used the same 17 h ([1801.01442](https://arxiv.org/abs/1801.01442)) and reports no image metrics. LipSync3D refuses to train on living politicians. V. The original paper reports only LSTM validation loss. V. Nobody reports lip-sync metrics on the addresses themselves. ?
- **Fit.** Long, HD, clean audio, varied sessions. Little emotion and no second speaker. The AD-NeRF and LSP Obama clips give the published bar on this identity ([§4.1](#41-obama-per-clip)). I

### 3.2 Per-identity clips from NeRF and Gaussian talking-head papers

Lengths, resolutions and frame rates come from MP4 headers read with range requests. V

| Clip | Frames / seconds | Video | Source | Download (2026-12-07) |
|---|---|---|---|---|
| `Obama` (AD-NeRF) | 8,000 / 320.0 | 450², 25 fps, ~0.64 Mbps | Not stated ? | [AD-NeRF repo](https://github.com/YudongGuo/AD-NeRF/tree/master/dataset/vids) `Obama.mp4`, HTTP 200 V |
| `May` | 6,073 / 242.9 | 512², 25 fps | YouTube [nOj49CzODEU](https://www.youtube.com/watch?v=nOj49CzODEU) ("Theresa May: Happy New Year"), alive V | [GeneFace Drive](https://drive.google.com/drive/folders/1vimGVNvP6d6nmmc8yAxtWuooxhJbkl68), [SyncTalk May.zip](https://drive.google.com/file/d/18Q2H612CAReFxBd9kxr-i1dD8U1AUfsV/view) (processed, 1.23 GB), HF mirrors (`camenduru/SyncTalk`, `JRodrigo01/Sync-Talk`) V |
| `Obama1` | 5,452 / 218.2 | 450², 25 fps | [25GOnaY8ZCY](https://www.youtube.com/watch?v=25GOnaY8ZCY), a weekly address V | GeneFace Drive V |
| `Obama2` | 6,455 / 258.2 | 512², 25 fps | [NGEvASSaPyg](https://www.youtube.com/watch?v=NGEvASSaPyg), 2020 commencement speech V | GeneFace Drive V |
| `Jae-in` | 10,377 / 415.2 | 450², 25 fps | ? | GeneFace Drive V |
| `Shaheen` | 6,702 / 268.1 | 512², 25 fps, 44.1 kHz | ? | GeneFace Drive V |
| `Lieu` | 7,032 / 281.3 | 512², 25 fps | ? | GeneFace Drive V |
| `Macron` (GeneFace copy) | 14,272 / 570.9 | 512², 25 fps | ? | GeneFace Drive V |
| `Macron` (TalkingGaussian cut) | 8,732 / 349.3 | 512², 25 fps | "captured from YouTube" | [TalkingGaussian Drive](https://drive.google.com/drive/folders/1E_8W805lioIznqbkvTQHWWi5IFXUG7Er) V |
| DFRF clips (cnn, cnn2, Engm, Engw, chinese, french, base) | 843–3,777 frames, 34–151 s | 512²; french at 29.95 fps | 12 YouTube videos of 11 people | [DFRF repo](https://github.com/sstzal/DFRF/tree/main/dataset/vids) V |

- All 8 files in the GeneFace Drive folder answered range requests with HTTP 206 and no quota error. V
- **Licence.** No clip has one. ER-NeRF: "Due to copyright restrictions, we can't distribute all of them." TalkingGaussian asks users to "comply with YouTube's copyright policies". V. Code licences: AD-NeRF, RAD-NeRF, GeneFace, ER-NeRF MIT; SyncTalk CC BY-NC 4.0 ([LICENSE](https://github.com/ZiqiaoPeng/SyncTalk/blob/main/LICENSE)); TalkingGaussian and InsTaG none. V
- **Content.** All are frontal, with a static camera and one background. ER-NeRF: "captured from the front view by a static camera". V. May and Shaheen have "accurate lip sync and large lip movements" ([SyncTalk README](https://github.com/ZiqiaoPeng/SyncTalk)). V. Macron is French with "mouth shape not obvious"; its self-driven Sync-C is 4.298 against more than 7 for the others ([TalkingGaussian #79](https://github.com/Fictionarry/TalkingGaussian/issues/79)). V
- **Split.** AD-NeRF, RAD-NeRF, ER-NeRF, SyncTalk and TalkingGaussian all use `train_val_split = int(valid_num * 10 / 11)` in `process.py`. The test set is the last 1/11 of tracked frames. V ([AD-NeRF](https://github.com/YudongGuo/AD-NeRF/blob/master/data_util/process_data.py), [SyncTalk](https://github.com/ZiqiaoPeng/SyncTalk/blob/main/data_utils/process.py), [ER-NeRF](https://github.com/Fictionarry/ER-NeRF/blob/main/data_utils/process.py)). For May that is 553 frames, as SyncTalk++ states. V
- **Fit.** Good bars, but 4–10 minutes of one static scene each. Too little and too uniform for the use case. Good as test sets. I

### 3.3 MEAD (Wang et al., ECCV 2020)

- 60 actors, 8 emotions at 3 intensities, 7 views, 1920×1080. V ([paper](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123660698.pdf)). About 39 min per speaker, read here as per view. V/I
- Per emotion 30 sentences (3 common, 7 emotion-related, 20 generic), plus 40 neutral. V. Actors read shared sentences, which gives other speakers' audio of the same text for cross-driving. I
- Only 48 actors (Part 0) are released. Part 1 is still "coming soon" ([#20](https://github.com/uniBruce/Mead/issues/20)). V. The [Drive folder](https://drive.google.com/drive/folders/1GwXP-KpWOxOenOxITTsURJZQ_1pkd4-j) is alive. Users report quota errors, missing views and a corrupt archive (#34, #9, #28). V. The project page returns 404. V
- Code is MIT. The dataset has no licence and the question in [#23](https://github.com/uniBruce/Mead/issues/23) is unanswered. Treat it as research only. V/I
- FlashLips trained both stages on MEAD among other sets. V ([v3 §4.1](https://arxiv.org/html/2512.20033v3))
- **Fit.** The widest mouth and emotion range here, and 7 head angles. A studio with one background and acted, short sentences. No per-identity bar. Frame rate not confirmed; widely reported as 30 fps. ?

### 3.4 Lip2Wav (Prajwal et al., CVPR 2020)

- 5 speakers (chem, chess, dl, eh, hs), about 20 h each, split 90/5/5 by video. V ([paper Table 1](https://arxiv.org/html/2005.08209v1))
- 766 of 767 YouTube IDs alive. V ([repo lists](https://github.com/Rudrabha/Lip2Wav/tree/master/Dataset)). Resolution not reported. eh and hs have no HD thumbnails, so they are likely SD. I
- Per-speaker numbers are lip-to-speech (STOI, ESTOI, PESQ), not video. V
- **Fit.** Hours of one person, but lectures with low emotion, face size unknown and third-party copyright. I

### 3.5 HDTF

- About 17 h annotated over ~369 source videos; median ~2.25 min per video. 199 videos at 1080p, 166 at 720p. V (computed from the repo's annotation files)
- Most footage of one identity: about 20.8 min over 3 videos (Cathy McMorris Rodgers). The longest continuous annotated segment is about 8.3 min (Mitt Romney). V (computed)
- 358 of 368 IDs alive. V. README: "available to download under a Creative Commons Attribution 4.0 International License". A 2026-12-04 issue asking about commercial use is unanswered ([#32](https://github.com/MRzzm/HDTF/issues/32)). V. The licence covers the annotations; the videos belong to their YouTube owners. I
- **No official test split.** Papers sample their own 20–100 clips. V. Generic editor numbers are in [§4.6](#46-hdtf-generic-editors-context-only).

### 3.6 GRID and TCD-TIMIT

- GRID: 34 talkers × 1,000 fixed-grammar sentences, 720×576 or 360×288, [CC BY 4.0 on Zenodo](https://zenodo.org/records/3625687). V. Per-speaker length is reported as 0.8 h (Lip2Wav) and 18 min 54 s (MEAD). V
- TCD-TIMIT: 62 speakers including 3 lipspeakers with about 0.5 h each; access needs a university account at [sigmedia.tcd.ie](https://sigmedia.tcd.ie/). V
- **Fit.** Neutral read speech from a fixed frontal camera. Too narrow. I

### 3.7 PATS, Speech2Gesture, TalkSHOW

- Speech2Gesture: 10 speakers, 144 h. Its Drive folder returns 404; the author took it down ([#23](https://github.com/amirbar/speech2gesture/issues/23)). V
- PATS: 25 speakers, 251 h, CC BY-NC 2.0. It distributes keypoints, audio features and YouTube links, no frames. V ([repo](https://github.com/chahuja/pats))
- TalkSHOW (SHOW): 4 speakers, 26.9 h, SMPL-X and audio after registration; the video Dropbox shows "File Deleted"; non-commercial. V ([SHOW](https://github.com/yhw-yhw/SHOW))
- **Fit.** Talk shows have small faces and frequent cuts. Nobody reports face metrics. I

### 3.8 DYNAMITE (arXiv 2612.07516, 4 Dec 2026)

- 30 participants (18 male, 12 female); "Each participant contributes 27–39 minutes of footage"; 4096×3008 at 30 fps; 12 synchronised cameras; wearable microphones. V ([HTML](https://arxiv.org/html/2612.07516))
- Unscripted face-to-face conversation; the facilitator's speech is removed. V
- Protocol: "a separate model is trained for each participant and evaluated on held-out speech segments from the same identity", split 70/10/20. Metrics PSNR, SSIM, LPIPS, FID, SyncNet confidence, LMD or PI-LMD. V
- Access: 4TU.ResearchData, controlled, "free of charge for approved research use". "The application procedure and complete licence terms will be provided with the dataset release." No date. V
- **Fit.** The closest match to this ticket in design. Not available yet. I

### 3.9 Web-scale 2025–2026 sets

| Set | Size | Per identity | Licence and access | Mark |
|---|---|---|---|---|
| [TalkVid](https://huggingface.co/datasets/FreedomIntelligence/TalkVid) | 7,729 speakers, 1,244 h, 3–30 s clips | ~10 min average | CC BY-NC 4.0; YouTube links on HF; processed clips by signed agreement | V / I (average) |
| [SpeakerVid-5M](https://huggingface.co/datasets/dorni/SpeakerVid-5M-Dataset) | 8,743 h, 5.2 M clips, 770 K dyadic pairs | ~6 min average | No licence field; YouTube IDs and annotations on HF | V / I |
| OpenHumanVid | 720p | ? | CC BY-NC-ND 4.0; form-gated, several "no reply" issues | V |
| VividHead (2026) | 782 h, ~60 K speakers, 512², 25 fps | ~0.8 min average | "Research and non-commercial"; ungated on HF | V / I |
| TalkCuts (NeurIPS 2025) | ~500 h, 1080p, >10 K identities | ~3 min average | ? | V / I |

None gives long single-identity footage. Useful for pre-training only. I

### 3.10 CelebV-HQ, TalkingHead-1KH, VFHQ, LRS3, VoxCeleb2

- All are many identities with seconds to a few minutes each. I
- CelebV-HQ and VFHQ are non-commercial. TalkingHead-1KH's source videos are CC BY 3.0, but users report its download script broken. V
- The LRS3 page returns 404. VGG says VoxCeleb2 files are "no longer available". V

---

## 4. The quality bar per candidate

Two warnings apply to every table.
- **Sync-C is not portable.** Ground-truth Sync-C on HDTF ranges from 7.73 to 8.99 between papers. On the same Obama clip and the same named cross-driving audio, RAD-NeRF gives ground truth 7.999 / 6.913 and TalkingGaussian 6.701 / 7.309. Wav2Lip scores above ground truth. V (tables below). So always recompute ground truth and the baselines with one script. I
- **Full-frame PSNR flatters mouth editors and 3D heads differently.** A mouth editor copies everything outside the mouth from the real frame. A NeRF head may use the real torso and background. Compare flash-lips first with the 2D editor rows, and use LMD and Sync as the main numbers. I

### 4.1 Obama, per clip

Self-driven, AD-NeRF `Obama`, last 1/11 as test ([RAD-NeRF Table 1](https://ar5iv.labs.arxiv.org/html/2211.12368)). V

| Method | PSNR | LPIPS | LMD | Sync | AUE |
|---|---|---|---|---|---|
| Ground truth | ∞ | 0 | 0 | 8.448 | 0 |
| Wav2Lip | 30.94 | 0.0639 | 3.318 | 7.756 | 1.120 |
| AD-NeRF | 25.53 | 0.0901 | 2.858 | 5.428 | 1.043 |
| RAD-NeRF | 34.00 | 0.0387 | 2.696 | 6.664 | 0.882 |

Cross-driven Sync, Testset A (SynObama demo audio) / Testset B (NVP demo audio). V

| Method | RAD-NeRF Table 2 | TalkingGaussian Table 2 ([HTML](https://arxiv.org/html/2404.15264v2)) |
|---|---|---|
| Ground truth | 7.999 / 6.913 | 6.701 / 7.309 |
| Wav2Lip | 9.257 / 8.565 | – |
| RAD-NeRF | 6.218 / 5.500 | 5.585 / 6.667 |
| ER-NeRF | – | 6.134 / 6.706 |
| TalkingGaussian | – | 5.962 / 6.737 |

- ER-NeRF's README gives Obama head-only numbers using the real torso: PSNR 35.607, LPIPS 0.0178, LMD 2.525. V
- Region: RAD-NeRF and ER-NeRF code computes PSNR and LPIPS on the full rendered frame. V. The RAD-NeRF paper does not state the region. V
- The Testset A/B audio files are not in the repos. They would have to be cut from the SynObama and NVP demo videos. ?

### 4.2 May, per clip

- SyncTalk README, self-driven on the last 553 frames: SyncTalk PSNR 32.201, LPIPS 0.0394, LMD 2.822; with Portrait (face pasted back) 37.644 / 0.0117 / 2.825. "This is for a single subject; the paper reports the average results for multiple subjects." V ([README](https://github.com/ZiqiaoPeng/SyncTalk))
- TalkingGaussian Table 2, cross-driven Sync-C, Testset A / B (ground truth 6.701 / 7.309): TalkingGaussian 4.774 / 5.441; ER-NeRF 3.639 / 4.141; AD-NeRF 4.757 / 5.319. V
- No 2D editor has a per-clip number on May. ?

### 4.3 Four-clip average: Obama, May, Macron, Lieu

[TalkingGaussian Table 1](https://arxiv.org/html/2404.15264v2), self-driven. PSNR and LPIPS on the whole image, SSIM on the face. V

| Method | PSNR | LPIPS | SSIM | LMD | Sync-C |
|---|---|---|---|---|---|
| Ground truth | – | 0 | 1.000 | 0 | 7.584 |
| Wav2Lip | – | – | – | 6.861 | 8.749 |
| IP-LAP | 35.34 | 0.0405 | 0.903 | 5.601 | 4.897 |
| DINet | 32.08 | 0.0393 | 0.856 | 6.411 | 6.321 |
| ER-NeRF | 32.83 | 0.0289 | 0.889 | 2.676 | 5.295 |
| TalkingGaussian | 33.61 | 0.0259 | 0.910 | 2.586 | 6.516 |

The four clips are confirmed by the author in [#79](https://github.com/Fictionarry/TalkingGaussian/issues/79). V. ER-NeRF Table 1 reports the same ground truth 7.584, so it likely used the same clips. I

### 4.4 SyncTalk multi-subject average

[SyncTalk Table 1](https://arxiv.org/html/2311.17590v2) (CVPR 2024), self-driven, averaged over subjects; no ground-truth row. Clips from AD-NeRF, GeneFace and ER-NeRF, average 8,843 frames. V. [SyncTalk++](https://arxiv.org/html/2506.14742v1) reuses the 2D rows. V

| Method | PSNR | LPIPS | MS-SSIM | FID | LMD | LSE-C |
|---|---|---|---|---|---|---|
| Wav2Lip | 33.44 | 0.0697 | 0.978 | 16.02 | 4.963 | 9.239 |
| VideoReTalking | 31.79 | 0.0488 | 0.968 | 9.206 | 5.858 | 7.968 |
| DINet | 31.65 | 0.0443 | 0.964 | 9.430 | 4.373 | 6.565 |
| IP-LAP | 35.15 | 0.0443 | 0.980 | 8.213 | 3.335 | 4.954 |
| SyncTalk (Portrait) | 37.40 | 0.0113 | 0.984 | 2.707 | 2.504 | 8.026 |
| SyncTalk++ | 36.38 | 0.0201 | 0.983 | 3.877 | 2.533 | 7.830 |

- Cross-driven LSE-C, Audio A / B: SyncTalk 6.67 / 6.26, DINet 5.70 / 5.11, IP-LAP 3.86 / 4.39. Wav2Lip and VideoReTalking are absent. V
- The exact subject list is unclear. The GeneFace folder's 8 clips average 8,045 frames, not 8,843. ?
- The SyncTalk++ code is not released ([#252](https://github.com/ZiqiaoPeng/SyncTalk/issues/252)). AUE and Sync computation questions are unanswered ([#187](https://github.com/ZiqiaoPeng/SyncTalk/issues/187)). V

### 4.5 MEAD, Lip2Wav, DYNAMITE

- MEAD: EVP reports aggregate numbers on MEAD (mouth landmark distance 2.45, SSIM 0.71, PSNR 29.53, FID 7.99), not per identity. V ([2104.07452](https://arxiv.org/abs/2104.07452)). No per-identity bar. ?
- Lip2Wav: lip-to-speech scores only (STOI 0.416 for chem, for example). Not a video bar. V
- DYNAMITE: per-identity protocol and metrics are defined; the dataset is not out. V

### 4.6 HDTF, generic editors (context only)

These are generic models evaluated on each paper's own HDTF sample. They do not compare with per-identity training and differ in subset, crop and audio pairing. V/I

| Paper (HDTF subset) | GT Sync-C | Wav2Lip | MuseTalk | LatentSync |
|---|---|---|---|---|
| [MuseTalk 1.5 report](https://arxiv.org/html/2410.10122v3) (26 videos, unpaired, 256²) | 7.73 | 7.42 | 6.53 | 7.90 |
| [Lip Forcing](https://arxiv.org/html/2606.11180) (33 clips × 81 frames, self, 512²) | 7.95 | 8.56 | 7.94 | 8.10 |
| [VidDub](https://arxiv.org/html/2611.03404) (HDTF-30, recon / replaced audio) | 8.72 | 9.18 / 8.78 | 8.47 / 7.12 (v1.5) | 9.36 / 8.16 (v1.6) |
| [LatentSync](https://arxiv.org/html/2412.09262) (30 videos, 256²) | – | 8.2 | 6.8 | 8.9 |

### 4.7 FlashLips' own evaluation

- 100 reconstruction videos and 100 cross-audio pairs sampled from HDTF, CelebV-HQ and CelebV-Text. No list is published. No single-identity clip. V ([v3 §4.1, Table 1](https://arxiv.org/html/2512.20033v3))
- Metrics: LipScore, FID, FVD, ID (FaceNet-512), PSNR, SSIM, LPIPS. No SyncNet metric. V
- Table 1, reconstruction / cross: FlashLips U-Net LipScore 0.70 / 0.38, FID 4.75 / 6.23, FVD 15.20 / 33.57, PSNR 32.86. LatentSync 0.55 / 0.33, FID 5.30 / 7.69, PSNR 33.61. KeySync 0.56 / 0.36. V
- LipScore is KeySync's [`evaluation/lipscore.py`](https://github.com/antonibigata/keysync) (Apache-2.0): cosine similarity of auto_avsr lip-reading features against the ground-truth video, so it needs a ground-truth video. V. LipScore values for the same method differ between the KeySync and FlashLips papers. V. Not portable either. I

### 4.8 Evaluation code

| Tool | Use | Licence and status | Mark |
|---|---|---|---|
| [joonson/syncnet_python](https://github.com/joonson/syncnet_python) | LSE-C / LSE-D | MIT, pushed 2026-04-17; the `syncnet_v2.model` weights URL returns 200 | V |
| [Wav2Lip `evaluation/`](https://github.com/Rudrabha/Wav2Lip/tree/master/evaluation) | LSE scripts on S3FD face tracks at 224², ±15-frame offset search; FID via pytorch-fid | Repo has no licence file; the model is non-commercial | V |
| [LatentSync `eval/`](https://github.com/bytedance/LatentSync) | SyncNet confidence; FVD on one 16-frame window per video; HyperIQA | Apache-2.0. For a long clip, cut many windows. | V / I |
| [TalkingGaussian `metrics.py`](https://github.com/Fictionarry/TalkingGaussian/blob/main/metrics.py) | PSNR, LPIPS, LMD (20 FAN mouth landmarks, centred) between two MP4s | No licence file | V |
| [KeySync `lipscore.py`](https://github.com/antonibigata/keysync) | LipScore | Apache-2.0 | V |
| pytorch-fid, clean-fid, LPIPS | FID, LPIPS | Apache-2.0, MIT, BSD-2 | V |
| InsightFace ArcFace | CSIM | Code MIT; models non-commercial research | V |
| [Whisper-AFE evaluations](https://github.com/pegahsalehi/Whisper-AFE-TalkingHeadsGen/tree/main/evaluations) | AUE, FID, LMD, LPIPS, PSNR, SSIM, Sync in one place | MIT | V |
| PVSync ([2610.09223](https://arxiv.org/abs/2610.09223)) | Viseme-level sync; Spearman 0.83 with humans vs 0.34 for LSE-C | "Upon acceptance"; no code | V |

---

## 5. Fallback sources

The first choice already uses a long public-domain source. This section is for the case where Obama does not suit, or a product needs footage it may use.

### 5.1 What to look for

| Need | Why | Mark |
|---|---|---|
| ≥ 30 min of one person, better 1–3 h over ≥ 5 sessions | The earlier run had ~13 min. Stage 2 needs many 2-second speech sequences. Whole sessions can be held out. | I |
| ≥ ~100 px between the eyes in the source | The 256 crop puts the eyes 97 px apart; less means upscaling. | I (§2) |
| 25 or 50 fps progressive, high bitrate (≥ ~6 Mbps at 1080p), original files rather than re-uploads | The pipeline only drops frames and runs at ~30 fps on 29.97 fps input. | V/I |
| One dominant voice, close microphone, no music bed, ≥ 16 kHz | The pipeline resamples to 16 kHz and uses VAD to cut sequences. | V |
| Wide mouth range: laughing, shouting, wide vowels, visible teeth and tongue; no beard or microphone over the mouth | The model's weak point is a muted mouth. | I |
| Head turns to about ±30°, several lighting set-ups and backgrounds, some camera moves; shots of ≥ 2 s without cuts | The use case moves and changes scene. Cuts break Stage 2 sequences. | I |
| Other voices in the same material (interviewers, reporters) | Cross-driving tests. | I |
| Public domain, CC BY, or own recording with a signed release | Non-commercial licences block a product. Publicity rights apply to real people. | I |

### 5.2 Concrete sources

| Source | What it offers | Licence | How we would set our own bar |
|---|---|---|---|
| **White House press briefings** (YouTube "The White House"; [Biden archive](https://bidenwhitehouse.archives.gov/copyright/) and earlier archives alive) | Hundreds of hours per press secretary; reporters' voices for cross-driving; more emotional range than addresses. Faces may be small at the podium. I | "Government-produced materials appearing on this site are not copyright protected" ([whitehouse.gov/copyright](https://www.whitehouse.gov/copyright/)); third-party content CC BY 3.0. V. Pool camera feeds may not be government-produced. ? | Hold out whole briefings by date. Run Wav2Lip, MuseTalk 1.5 and LatentSync 1.6 on them. |
| **US Department of Defense / [DVIDS](https://www.dvidshub.net/about/copyright)** | Press briefings and interviews, often 1080p. Per-person hours vary. I | Works by US government employees "are not eligible for copyright protection in the United States"; no endorsement; "do not waive any publicity or privacy rights". V | Same as above. |
| **NASA video** ([media guidelines](https://www.nasa.gov/nasa-brand-center/images-and-media/), [images.nasa.gov](https://images.nasa.gov/)) | Astronaut interviews, ISS downlinks with moving cameras, press conferences. Hours per person are likely small. I | "Generally are not subject to copyright in the United States". Current astronauts' likeness cannot be used commercially. V | Pool all footage of one astronaut; hold out one event. |
| **European Parliament plenary** ([multimedia centre](https://multimedia.europarl.europa.eu/)) | 1080p, several camera angles, emotional debate, many languages. Each speech is short, so per-person hours build up only over a term. I | Reuse "for personal use or for further non-commercial or commercial dissemination", provided "the source is acknowledged"; partial reuse must cite the item's URL ([legal notice](https://www.europarl.europa.eu/legal-notice/en/)). Persons depicted are not addressed. V | Hold out one plenary session; cross-drive with other MEPs' speeches. |
| **CC BY conference talks** ([media.ccc.de](https://media.ccc.de/about.html)) | 30–60 min talks by one speaker. Stage shots, so faces are often small. I | "The license displayed in the actual video file applies"; CC BY 4.0 is the example given. V | Only if a talk has a close camera. |
| **Own recording of the character** | Exactly the use case: scripted phoneme-rich text, emotion, moving camera, several scenes, other speakers. | Owned, with a signed release. The only clean path to a product. I | Hold out one whole session and the last 1/11 of each other session; run the same baselines. |

**Our own bar, for any of these (I):**
1. Hold out one whole session, plus the last 1/11 of every other session (the NeRF convention).
2. Self-driven: PSNR, SSIM and LPIPS on the face crop and on a mouth box; LMD; FID; FVD over many 16-frame windows; LSE-C/D; LipScore; ArcFace CSIM.
3. Cross-driven: audio from other held-out sessions of the same person, and from other speakers. LSE-C/D, plus mouth-opening statistics against the ground-truth distribution for the muted-mouth symptom, and the LAB colour difference in a ring around the mask for the colour symptom (see [LANDSCAPE.md](LANDSCAPE.md) §1).
4. Report the ground truth's LSE-C, and the source video with mismatched audio as a floor.
5. Run stock Wav2Lip, MuseTalk 1.5, LatentSync 1.6 and ComplexSync's one-step model on the same frames with the same scripts.

---

## 6. Gaps

- **Source of the AD-NeRF `Obama` clip.** Closed by [DA-01](../data/tickets/DA-01-the-obama-addresses-on-the-trainers/README.md): the Oval Office address on the BP oil spill, 2010-06-15, not a weekly address. Its transcript and audio match the archive's (97.5% of word 4-grams; audio aligned at 25.883 s). No weekly address is excluded from training. V
- **Cross-driving audio of the published protocols.** Testset A/B (SynObama and NVP demo audio) are not distributed. SyncTalk's Audio A/B are not named. ?
- **No MuseTalk or LatentSync numbers on any per-identity clip.** The 2D rows on per-identity clips stop at Wav2Lip, VideoReTalking, DINet, TalkLip and IP-LAP. ?
- **SyncTalk's exact subject list** does not match the GeneFace files (8,843 vs 8,045 average frames). ?
- **Resolution of each address.** Closed by DA-01: of the 387 archive MP4s, 220 are 1080p and 167 are 720p. V
- **Face size in the addresses** against the ~100 px eye-distance rule. Not measured. ?
- **Comparing on full frames** needs a paste-back step and the per-frame affine transform, which the pipeline does not store. V (code) / I (need)
- **Pipeline issues found while reading** (for RS-03): wrong waveform timestamps when `frame_skip > 1`; ~30 fps processing of 29.97 fps input; joins across video boundaries in Stage 2 sequences; random per-frame Stage 1 split. I
- **Licences.** MEAD has no dataset licence. HDTF's commercial status is unanswered. Every NeRF clip is third-party footage. Public-domain government video still carries publicity and endorsement limits. V/I
- **DYNAMITE release date.** Not given. ?
- **No shared measure of mouth expressiveness.** Nobody reports mouth-opening amplitude against ground truth, and PVSync's code is not out. V/?
