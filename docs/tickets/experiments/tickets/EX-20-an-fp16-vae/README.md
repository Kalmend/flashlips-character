# EX-20: An fp16 VAE: training and inference speed at the same quality

| | |
|---|---|
| **Type** | Experiment (a numerics change to the incumbent VAE) |
| **Category** | Training recipe |
| **Source** | [DP-02](../../../deployment/tickets/DP-02-training-throughput-on-the-t4-hosts/README.md)'s profile on a T4 |
| **Depends on** | Step 1: real frames ([DA-01](../../../data/tickets/DA-01-the-obama-addresses-on-the-trainers/README.md)). Step 3: [EX-01](../EX-01-an-evaluation-harness/README.md) and [EX-02](../EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md) |
| **Related** | [EX-04](../EX-04-lab-colour-harmonisation-after-decoding/README.md) (colour after decoding) |
| **Estimate** | Half a day for steps 1-2; a Stage 1 run for step 3 |
| **Status** | Agreed by Oliver (2026-12-07): steps 1-2 run once DA-01 has real frames; he decides on the baseline from them. Incumbent: the SDXL VAE in fp32 |

## Motivation

On a T4, the frozen SDXL VAE's decoder takes **67%** of a Stage 1 training step: 474 ms forward and 446 ms backward per batch of 4, out of 1,367 ms (DP-02, `torch.profiler`). It runs in fp32 because `visual_editor.py` turns autocast off for the VAE: the original SDXL VAE overflows in fp16. The encoder adds another 13% when the reference is re-encoded. `madebyollin/sdxl-vae-fp16-fix` is the SDXL VAE fine-tuned to run in fp16. Its decoded images differ slightly from the original's. The decoder also runs once per frame at inference, so it bears on the real-time budget too.

**Example.** The T4 runs fp16 on its tensor cores, which fp32 cannot use. If fp16 makes the decoder 2-4× faster, the whole step gets about 1.5-2× faster, and one T4 goes from about 3 to 4.5-6 samples/s. A 50-epoch Stage 1 run on data the size of the earlier footage (about 17k training frames) then drops from about 77 h on one GPU to 40-50 h. Across a host's four GPUs, it drops from about 20 h to 10-13 h. I The cost would be a small change in how the editor's output is decoded, which could touch the colour symptom either way.

## What to try

1. **Round trip, no training.** On held-out real frames, encode and decode with:
   - the SDXL VAE in fp32;
   - the fp16-fix VAE in fp16;
   - the original encoder with the fp16-fix decoder, which would keep the stored latents.

   Measure PSNR, LPIPS and colour ΔE (LAB) against the input, over the whole crop and inside the mouth mask.
2. **Speed:**
   - decode forward + backward and encode on a T4 (DP-02 measures this);
   - training samples/s;
   - inference frames/s on the local GPU.
3. **If step 1 shows no meaningful loss:** a Stage 1 run with the fp16-fix VAE against EX-02's, on EX-01's metrics.

## Measured so far

DP-02 timed both VAEs on Trainer-2 (one T4, batch 4 at 256², on the synthetic smoke frames, so the PSNR column says nothing about real faces). [DP-02](../../../deployment/tickets/DP-02-training-throughput-on-the-t4-hosts/README.md#the-sdxl-vae-in-fp16-input-for-ex-20) has the method.

| VAE | Encode (ms) | Decode fwd (ms) | Decode fwd+bwd (ms) | Peak memory | Finite | Round-trip PSNR |
|---|---|---|---|---|---|---|
| `stabilityai/sdxl-vae`, fp32 (incumbent) | 195.8 | 493.7 | 945.4 | 6.40 GB | yes | 34.36 dB |
| `madebyollin/sdxl-vae-fp16-fix`, fp16 | 81.2 (2.4×) | 223.1 (2.2×) | 367.0 (2.6×) | 3.22 GB | yes | 34.39 dB |
| `stabilityai/sdxl-vae`, fp16 | 81.1 | 208.6 | 361.1 | 3.22 GB | **NaN** | - |

The fp16-fix decode is 46.3 dB PSNR from the fp32 decode. A self step would go from about 1.30 s to about 0.65 s (an estimate from the VAE share). Step 2's first item is done; step 1 still needs real frames, which DA-01's benchmark clip now provides (`obama_bench_test` on Trainer-1).

## How to measure

Step 1's round-trip errors; EX-01's mouth opening, Sync-C, seam ΔE and LPIPS for step 3; samples/s and inference frames/s.

## Out of scope

- Other autoencoders (TAESD-XL and the like), which trade more quality for speed.

## Done when

- [ ] Step 1's table is recorded here.
- [ ] Oliver decides from it whether the baseline (EX-02) trains with the fp16 VAE, or whether this waits for step 3.
