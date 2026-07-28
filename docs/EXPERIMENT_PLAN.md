# TS-PTQ v0 Experiment Plan

## Decision

Use fake quantization for v0.

The current question is whether quantization-induced trajectory bifurcation is
real and predictive. Packed kernels, latency, and exact GPTQ/AWQ reproduction
are not needed for that diagnostic. Real backends should be added only if the
fake-quant diagnostic passes the go/no-go tests below.

## Stage 1: Diagnose Bifurcation

Run FP16 teacher and fake-quant student on the same reasoning prompts with
greedy decoding.

Primary outputs:

- FP16 generated tokens and final answer.
- Quantized generated tokens and final answer.
- First free-generation divergent token.
- Answer flip indicator: FP16 correct and quantized wrong.

## Stage 2: Measure Token-Level Signals

Run teacher-forced comparison on the FP16 generated path.

Per generated token, record:

- FP16 and quantized top-1 token.
- FP16 and quantized top-1 margin.
- FP16-to-quantized logit KL and JS.
- Target-token NLL delta.
- Hidden cosine and relative L2 at selected layers.
- Bifurcation risk score.

## Stage 3: Test Predictiveness

Aggregate per-token signals into record-level features and predict answer flip.

Compare AUROC for:

- bifurcation risk;
- margin-only risk;
- logit JS;
- hidden relative L2;
- target NLL delta.

## Go/No-Go

Continue only if:

- first divergence is common in quantized failures;
- answer flips occur earlier in the trajectory than non-critical divergences;
- bifurcation risk beats logit JS, hidden drift, and margin-only features by a
  useful margin;
- W3A16 shows stronger effects than W4A16;
- GSM8K and MATH500 trends point in the same direction.

Stop or reframe if the effect is explained by task calibration alone, ordinary
hidden/logit KD, or output-aware loss.

