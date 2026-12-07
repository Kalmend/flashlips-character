# EX-13: Stage 2 conditioning from v3: K = 4 reference lips vectors and an audio emotion class

| | |
|---|---|
| **Type** | Experiment (Stage 2 inputs behind config; a Stage 2 run per variant) |
| **Category** | Audio (Stage 2) |
| **Source** | [PAPER.md](../../../research/PAPER.md) §3 and §4.4 (Table A.3: wav2vec 512-D, a 7-class emotion `e(a)`, K = 4 reference lips vectors, 60-frame windows); [AUDIT.md](../../../research/AUDIT.md) §3 E5; README ("Emotion encoder e(a)" and "K source lip latents": not implemented) |
| **Depends on** | [EX-12](../EX-12-pretrained-streaming-speech-features/README.md) (the audio front end) |
| **Related** | [EX-10](../EX-10-the-reference-must-not-supply-the-mouth/README.md) |
| **Estimate** | 2 days, plus a Stage 2 run per variant |
| **Status** | Proposed (2026-12-07) |

## Motivation

The paper conditions Stage 2 on more than audio: K = 4 lips vectors from reference frames of the target, and a 7-class emotion recognised from the audio. These are the paper's own levers for an expressive mouth: the reference vectors tell Stage 2 how this character's mouth moves, and the emotion class tells it how intensely. The README lists both as not implemented. With one character, the reference vectors may matter less than in the paper (Stage 2 sees only this character), and the emotion class may matter more (a streaming avatar has to sound and look excited or calm).

**Example.** The paper: "beyond 4 gains are marginal and we occasionally observe sync degradation, likely because too much identity information reduces the work done by audio-to-lips network".

## What to try

1. **Variant A:** K = 4 reference lips vectors (from the curated reference pool) as extra conditioning tokens.
2. **Variant B:** a 7-class audio emotion (a pretrained speech emotion recogniser) as a conditioning embedding.
3. **Variant C:** both. Also K = 1 and K = 8 to check the paper's claim on one character.

## How to measure

The z_lips variance ratio from EX-12, EX-01's mouth opening and Sync-C, self- and cross-driven; for variant B, mouth opening on emotional against calm held-out speech.

## Out of scope

- The flow-matching transformer itself; the head stays whatever EX-12 settles on.

## Done when

- [ ] The variants against the EX-12 result on the metrics above.
- [ ] Each input is added only if it helps on those metrics within the latency budget; the outcome is recorded here.
