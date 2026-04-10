# TiDE-PPO: Edge-Ready Reinforcement Learning for Smart Home Energy Management

[![Paper](https://img.shields.io/badge/Paper-IoTCPS%202026-blue)](https://www.sciencedirect.com/journal/internet-of-things-and-cyber-physical-systems)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange)](https://tensorflow.org)
[![PlatformIO](https://img.shields.io/badge/PlatformIO-ESP32-red)](https://platformio.org)
[![Reproducibility](https://img.shields.io/badge/Reproducibility-35%2F35%20✓-brightgreen)](CHECKLIST_IoTCPS.md)

> **Supplementary Material** for the paper:
>
> **"TiDE-PPO: An Edge-Native Cyber-Physical Framework for Real-Time Smart Home Energy Management on IoT Microcontrollers"**
>
> A. Tokhmetov, A. Kassekeyeva, M. Kenesbai, L. Tanchenko, R. Baynazarova
> *Internet of Thingsevier, 2026*

---

## Overview

This repository contains all code, model weights, data, and deployment configurations to **fully reproduce** the hardware results reported in the paper.

The framework combines a frozen **TiDE** (Time-series Dense Encoder) with a **PPO** reinforcement learning agent, quantized to **INT8** and deployed on an **ESP32-WROOM-32** microcontroller.

### Key Results (reproduced by this repository)

| Metric | Paper Value | How to Verify |
|--------|-------------|---------------|
| INT8 model size | **15.84 KB** | `python code/quantize_int8_tflm.py --quantize` |
| Tensor arena (SRAM) | **15.5 KB** | Serial log: `Arena: XXXX bytes used` |
| Inference latency | **34.2 ± 1.5 ms** | Serial log after 100 runs |
| Energy per inference | **16.9 mJ** | Nordic PPK2 @ 100 kHz |
| Cost reduction (dynamic pricing) | **27.1%** vs passive baseline | `code/run_sensitivity_beta_lambda.py` |
| SoC violations | **0** in all scenarios | Sensitivity sweep results |

---

## Repository Structure

```
TiDE-PPO-ESP32-Supplementary/
│
├── README.md                          ← This file (GitHub)
├── Supplementary_README.md            ← Full step-by-step instructions (for journal)
├── CHECKLIST_IoTCPS.md                ← IoTCPS reproducibility checklist (35/35 ✓)
│
├── code/
│   ├── quantize_int8_tflm.py          ★ INT8 quantization pipeline (PyTorch→TFLite)
│   ├── model_tide.py                  ← TiDE encoder architecture (PyTorch)
│   ├── env_tide_wrapper_v2.py         ← CityLearn 2022 + TiDE Gymnasium wrapper
│   ├── run_sensitivity_beta_lambda.py ← β×λ hyperparameter sweep
│   └── run_full_sensitivity.py        ← Full sensitivity analysis script
│
├── checkpoints/
│   └── tide_model_final.pth           ← Pre-trained TiDE encoder weights
│       (ppo_tide_agent_variantA.zip — trained PPO agent, not included: >100 MB)
│
├── data/
│   ├── schema_with_ev.json            ← CityLearn 2022 schema + EV configuration
│   └── ev_profile_1.csv               ← EV availability/demand profile (8760 h)
│
├── results/
│   └── sensitivity_beta_lambda.json   ← β×λ sweep results (Tables A/B in paper)
│
├── esp32_deployment/
│   ├── platformio.ini                 ← PlatformIO project (esp-tflite-micro ^2.15.0)
│   ├── include/
│   │   ├── model_settings.h           ← Model dimensions, arena size, constants
│   │   └── tflm_utils.h               ← TFLM init, quantize/dequantize helpers
│   └── src/
│       ├── main.cpp                   ★ Inference loop with latency measurement
│       └── model_int8.cc              ← INT8 binary (PLACEHOLDER — generate first)
│
└── figures/
    ├── Figure_1.svg                   ← System architecture diagram
    ├── Figure_2.png … Figure_8.png   ← Paper figures (regenerated)
```

---

## Quick Start

### Requirements

```bash
pip install tensorflow>=2.15 torch stable-baselines3 onnx onnx-tf numpy
pip install citylearn==2.3.1 gymnasium platformio
```

### Step 1 — Quantize the model (PC)

```bash
# Run full INT8 quantization pipeline in one command:
python code/quantize_int8_tflm.py --all

# Expected output:
#   ✓ FP32 model exported → checkpoints/tide_ppo_actor_fp32.onnx
#   ✓ TFLite FP32 model  → checkpoints/tide_ppo_actor_fp32.tflite
#   ✓ INT8 model size: 15.84 KB → checkpoints/tide_ppo_actor_int8.tflite
#   ✓ C header generated → esp32_deployment/src/model_int8.cc
```

> **Note:** `ppo_tide_agent_variantA.zip` (trained PPO agent, ~110 MB) is required for this step. Place it in `checkpoints/` before running. The pre-trained TiDE encoder `tide_model_final.pth` is already included.

### Step 2 — Flash to ESP32

```bash
cd esp32_deployment/
pio run --target upload
pio device monitor   # 115200 baud
```

### Step 3 — Verify results on Serial Monitor

```
[TFLM OK] Model loaded successfully.
  Input:  dims=[1,94], dtype=8 (INT8), scale=0.007812, zero_point=0
  Arena:  15872 bytes used / 16384 allocated (15.5 KB / 16.0 KB)
[STATS] Latency over last 100 runs: 34.2 ± 1.4 ms  (Paper: 34.2 ± 1.5 ms)
```

---

## Model Architecture

```
Observation (94-dim, Variant A)
  = 28 CityLearn base features
  + 64 TiDE latent (frozen encoder)
  + 2 EV features (SoC + plugged-in status)
          │
          ▼
    PPO Actor MLP
    Linear(94→64) → Tanh
    Linear(64→64) → Tanh
    Linear(64→1)  → Tanh
          │
          ▼
    Action: EV charging power ∈ [-1, 1]
    (rescaled to [0, 6.6 kW])
```

**TiDE Encoder** (frozen during PPO training):
- Input: 24-step load history window
- Architecture: `feature_encoder → 3×ResBlock(64) → encoder → 3×ResBlock(64) → decoder`
- Output: 64-dim latent embedding
- Complexity: O(L) — linear in sequence length

---

## Sensitivity Analysis

The paper reports a β×λ hyperparameter sweep (Section 3.4). Pre-computed results are in `results/sensitivity_beta_lambda.json`.

To reproduce the sweep from scratch (~3–4 hours on a standard workstation):

```bash
python code/run_sensitivity_beta_lambda.py
```

Key findings:
- **β robust**: normalized reward CV < 0.2% across β ∈ {1, 3, 6, 9, 12, 15}
- **λ invariant**: all λ variants produce identical results — emergent safety (zero SoC violations across all runs, so the safety penalty C_safety ≡ 0)

---

## Hardware Setup (Energy Measurement)

To reproduce the **16.9 mJ/inference** measurement:

1. Connect **Nordic PPK2** between USB supply and ESP32 VIN (Source Meter mode, 3.3 V)
2. Enable **100 kHz** sampling in nRF Connect for Desktop → PPK2
3. Record waveform during 100 inference cycles
4. Energy = ∫ V·I(t) dt over one 34.2 ms inference window

See [Supplementary_README.md](Supplementary_README.md) for the full measurement protocol (Phase 4).

---

## Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| `AllocateTensors() failed` | `model_int8.cc` is placeholder | Run `--gen-header` step first |
| `Schema version mismatch` | Library/TF version mismatch | Use `esp-tflite-micro @ ^2.15.0` |
| Model size ≠ 15.84 KB | Wrong network depth | Verify `HIDDEN_SIZE=64`, `n_layers=2` |
| Latency >> 34 ms | CPU at 80/160 MHz | Add `setCpuFrequencyMhz(240)` in `setup()` |
| `AddRelu6 failed` | Missing op | Add `resolver.AddRelu6()` in `tflm_utils.h` |

---

## Citation

If you use this code or data, please cite:

```bibtex
@article{tokhmetov2026tideppo,
  title   = {Edge-Ready Lightweight Neural Architecture for Real-Time Smart Home
             Energy Management Using TiDE-Informed Reinforcement Learning},
  author  = {Tokhmetov, Akylbek and Kassekeyeva, Aislu and Kenesbai, Meruert
             and Tanchenko, Liliya and Baynazarova, Rysgul},
  journal = {Internet of Things and Cyber-Physical Systems},
  year    = {2026},
  publisher = {Elsevier},
  doi     = {10.1016/j.iotcps.2026.XXXXXX}
}
```

> **Note:** Replace `XXXXXX` with the actual DOI once the paper is published.

---

## License

- **Code**: [MIT License](LICENSE)
- **Data**: CityLearn 2022 dataset is subject to its own license — see [CityLearn GitHub](https://github.com/intelligent-environments-lab/CityLearn)
- **Model weights**: Released for research purposes only

---

## Reproducibility

This repository achieves a **35/35** score on the IoTCPS reproducibility checklist.
See [CHECKLIST_IoTCPS.md](CHECKLIST_IoTCPS.md) for details.
