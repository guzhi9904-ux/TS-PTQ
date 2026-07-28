# TS-PTQ

TS-PTQ is a diagnostic harness for testing whether post-training quantization
causes early autoregressive trajectory bifurcations in reasoning LLMs.

This first version intentionally uses fake quantization. The goal is to test
the research hypothesis before investing in a full GPTQ/AWQ backend:

```text
Does low-bit PTQ create early token-path bifurcations that predict answer flips
better than standard reconstruction, logit, hidden, or activation statistics?
```

## Scope

The included quantizers are diagnostic proxies:

- `fake_gptq`: groupwise weight-only fake quantization at the requested bit
  width, used as a W3A16 GPTQ-budget proxy.
- `fake_awq`: activation-aware input-channel scaling followed by groupwise
  weight-only fake quantization, used as a W4A16 AWQ-style proxy.

They return dequantized floating-point weights and do not claim memory or
latency speedups. Real AutoGPTQ/AWQ integration should be added only after the
trajectory-bifurcation signal is empirically useful.

## Repository Layout

```text
configs/
  diagnostic_qwen25_1p5b.yaml
  diagnostic_qwen25_7b.yaml
scripts/
  run_diagnostic.py
  analyze_bifurcation.py
src/ts_ptq/
  answer_extract.py
  analysis.py
  config.py
  datasets.py
  fake_quant.py
  io.py
  metrics.py
  models.py
  risk_scores.py
  trace_runner.py
  trace_schema.py
tests/
```

## Install

```bash
pip install -e ".[test]"
```

For real model runs you also need a working PyTorch/Transformers environment
and access to the selected Hugging Face model and dataset.

## Run a Smoke Diagnostic

Start with the 1.5B config to validate the full pipeline:

```bash
python scripts/run_diagnostic.py --config configs/diagnostic_qwen25_1p5b.yaml --limit 8
python scripts/analyze_bifurcation.py --traces outputs/qwen25_1p5b_fake_gptq_w3a16/traces.jsonl
```

Then switch the config quantizer to `fake_awq_w4a16` or run the 7B config on a
server.

## What Counts as a Positive Signal

Continue toward a method paper only if the diagnostic results show:

- early free-generation divergence is strongly associated with answer flips;
- bifurcation risk has higher AUROC than logit JS, hidden drift, margin-only,
  and coarse quantization-noise summaries;
- W3A16 shows stronger bifurcation behavior than W4A16;
- the same trend appears on GSM8K and MATH500.

If the gain disappears once calibration data, hidden/logit KD, or output-aware
baselines are matched, the idea should be stopped or reframed.

