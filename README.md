# The Model Parking Tax

[![arXiv](https://img.shields.io/badge/arXiv-2605.23918-b31b1b.svg)](https://arxiv.org/abs/2605.23918)

Companion repository for *"The Model Parking Tax: Configuration-Induced Idle Power in GPU LLM Inference Serving"* ([arXiv:2605.23918](https://arxiv.org/abs/2605.23918)).

## Overview

This paper presents the first cross-architecture measurement of idle GPU power as a function of VRAM allocation. We combine 17 days of production telemetry (599,276 idle samples, 16 H100 GPUs) with controlled dose-response experiments on four GPU architectures: NVIDIA H100 (HBM3), A100 (HBM2e), L40S (GDDR6), and B200 (Blackwell, HBM3e).

**Key finding:** Idle GPU power is *piecewise constant* across all four architectures tested (H100/HBM3, A100/HBM2e, L40S/GDDR6, B200/HBM3e). The CUDA context forces a discrete DVFS transition (+26--67 W), while the marginal VRAM effect is bounded below measurement relevance (|beta| < 0.02 W/GB). NVIDIA's `CUDA_DISABLE_PERF_BOOST` flag recovers ~95--100% of the overhead on all four, with no measured steady-state latency penalty on H100 and A100 (the first request after idle takes ~150--220 ms longer) and no throughput penalty in an H100 load test. On a 4xH100 node, the tax multiplies linearly at ~52 W/GPU across TP, DP, and mixed configurations.

## Repository Structure

```
paper/
  parking_tax.tex                       Paper source (arXiv v3)
  *.png                                 Generated figures

experiments/                            Experiment runner scripts
  dose_response.py                      VRAM dose-response (auto-detects GPU arch)
  model_validation.py                   Real model validation (Qwen2.5-7B)
  perf_boost.py                         CUDA_DISABLE_PERF_BOOST evaluation
  multi_gpu.py                          Multi-GPU TP/DP scaling (4xH100)
  latency_retest.py                     Focused latency retest protocol
  scheduler_simulation.py               Breakeven scheduler simulation (assumed load cost)
  test_scheduler_simulation.py          Accounting checks for the simulation
  throughput_benchmark.py               Sustained-throughput test with/without the flag
  utils.py                              Shared helpers (nvidia-smi, vLLM lifecycle)

analysis/                               Analysis and figure generation
  phase1_telemetry.py                   Phase 1 production telemetry analysis
  phase2_controlled.py                  Phase 2 controlled experiment analysis
  generate_paper_figures.py             Phase 2 dose-response figures
  generate_perf_boost_figures.py        Perf-boost power/latency figures
  generate_multi_gpu_figures.py         Multi-GPU scaling figures
  generate_new_experiments_figures.py   Four-architecture flag, B200 and throughput figures
  sensitivity_analysis.py              Industry-scale sensitivity analysis
  supplementary_figures.py              Phase 1 supplementary figures
  results/                              Precomputed results (JSON, CSV)

data/
  telemetry/                            Phase 1 raw CSVs (6-23 March 2026)
  raw/                                  Experiment data (JSONL)
    h100_dose_response.jsonl            H100 dose-response (paper)
    a100_dose_response.jsonl            A100 dose-response (paper)
    l40s_dose_response.jsonl            L40S dose-response (paper)
    l40s_dose_response_flag.jsonl       L40S dose-response with the flag
    b200_dose_response.jsonl            B200 dose-response
    b200_dose_response_flag.jsonl       B200 dose-response with the flag
    h100_model_validation.jsonl         Qwen2.5-7B idle power validation
    l40s_model_validation.jsonl         Qwen2.5-7B idle power validation, L40S
    h100_cold_start_traces.jsonl        Cold-start power traces (1 Hz)
    perf_boost_h100_sxm.jsonl           Flag evaluation, H100 SXM
    perf_boost_a100_sxm4.jsonl          Flag evaluation, A100 SXM4
    latency_retest_h100_sxm.json        Latency retest, H100
    latency_retest_a100_sxm4.json       Latency retest, A100
    multi_gpu.jsonl                     4xH100 TP/DP scaling experiment
    throughput_h100_sxm.json            H100 throughput, flag on/off

scraper/                                Phase 1: production telemetry collection
  scrape.py                             DCGM metric collection daemon (Prometheus)
  preprocess.py                         Raw CSV pipeline
  workload_classifier.py                K8s metadata to workload labels
  config.yaml                           Metric definitions and classification rules
  validate.py                           Data validation checks
```

## Reproducing Results

### Prerequisites

- Python 3.12+
- [uv](https://github.com/astral-sh/uv) (Python package manager)
- GPU access required only for running experiments (not for analysis)

### Setup

```bash
uv sync
cp .env.example .env  # only needed for scraper
```

### Running Analysis

```bash
# Regenerate all paper figures
uv run python analysis/generate_paper_figures.py
uv run python analysis/generate_perf_boost_figures.py
uv run python analysis/generate_multi_gpu_figures.py
uv run python analysis/generate_new_experiments_figures.py

# Phase 2 analysis (controlled experiments)
uv run python analysis/phase2_controlled.py --experiment data/raw/h100_dose_response.jsonl

# Sensitivity analysis (industry-scale estimates)
uv run python analysis/sensitivity_analysis.py
```

### Running Experiments (requires GPU access)

```bash
# Dose-response (auto-detects GPU, ~3.5 hours full / ~45 min quick)
uv run python experiments/dose_response.py --gpu 0
uv run python experiments/dose_response.py --gpu 0 --quick

# CUDA_DISABLE_PERF_BOOST (requires driver >= 580.105.08)
uv run python experiments/perf_boost.py --gpu 0

# Multi-GPU (requires 4xH100 SXM with NVLink)
uv run python experiments/multi_gpu.py          # full (~6.5 hours)
uv run python experiments/multi_gpu.py --quick  # quick (~3.5 hours)
uv run python experiments/multi_gpu.py --smoke-test

# Sustained throughput with/without the flag
uv run python experiments/throughput_benchmark.py --gpu 0

# Real model validation
uv run python experiments/model_validation.py --gpu 0

# Scheduler simulation (no GPU needed)
uv run python experiments/scheduler_simulation.py
uv run python experiments/test_scheduler_simulation.py
```

### Collecting Telemetry (requires Prometheus/DCGM infrastructure)

```bash
# Edit .env with your Prometheus/DCGM endpoints
uv run python scraper/scrape.py --daemon
uv run python scraper/preprocess.py --hosts <hostname>=node-1 <hostname>=node-2
uv run python scraper/test_preprocess.py
```

## Phase 1 Telemetry Data

The raw Phase 1 telemetry (17.4 days, 599,276 idle samples from 16 H100 GPUs) totals ~6.8 GB of daily CSV files. The precomputed Phase 1 results in `analysis/results/phase1_results.json` contain all statistics reported in the paper. Contact the authors for raw telemetry access.

**Correction (December 2026):** v1 and v2 of the paper reported 335,267 idle samples from 14 GPUs and a pooled CUDA context effect of +70.9 W. `scraper/preprocess.py` was dropping every sample without a Kubernetes pod label. With all samples, the effect is 56.1 W and 50.7 W within the two nodes (+63.2 W pooled). The controlled experiments do not use this data and are unchanged. The scheduler simulation also had accounting errors (serving time was not charged to the evicting policies, and loading time was added on top of the 24 hours); corrected savings are 8.9--20.8%, previously 8.2--23.0%.

## Citation

If you use this work, please cite:

```bibtex
@article{vadari2026parkingtax,
  title={The Model Parking Tax: Configuration-Induced Idle Power in GPU LLM Inference Serving},
  author={Vadari, Sai Sathvik},
  journal={arXiv preprint arXiv:2605.23918},
  year={2026}
}
```

## License

MIT
