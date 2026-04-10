// model_settings.h
// =============================================================================
// Model dimensions and TFLM configuration for TiDE-PPO INT8 actor.
// These constants must match the quantized model in model_int8.cc.
//
// Architecture (Variant A, Section 3.3):
//   Observation: 28 (CityLearn base) + 64 (TiDE latent) + 2 (EV) = 94 dims
//   Action:      1 (continuous EV charging power, [-1, 1] before rescaling)
//   Hidden:      64 → 64 (two MLP layers, Tanh activation)
//   Quantization: Full INT8 (weights + activations + I/O)
//
// Quantization parameters (set by quantize_int8_tflm.py):
//   Input  scale/zero_point: determined from CityLearn test set calibration
//   Output scale/zero_point: determined from policy output range
//
// Paper: IoTCPS 2026 | Table 11a: Model size = 15.84 KB, SRAM = 15.5 KB
// =============================================================================

#ifndef MODEL_SETTINGS_H
#define MODEL_SETTINGS_H

// ── Input/Output Dimensions ──────────────────────────────────────────────────
// Must match OBS_DIM in quantize_int8_tflm.py
constexpr int kNumInputs  = 94;  // Observation vector dim (Variant A)
constexpr int kNumOutputs = 1;   // Action dim (EV charging power)

// ── Tensor Arena Size ────────────────────────────────────────────────────────
// Measured SRAM usage: 15,872 bytes (15.5 KB) per Table 11b
// We allocate 16,384 bytes (16 KB) with a ~512-byte safety margin.
// Reducing below 15,360 will cause AllocateTensors() to fail.
constexpr int kTensorArenaSize = 16384;  // 16 KB

// ── Action Rescaling (Section 3.1) ───────────────────────────────────────────
// Raw INT8 output ∈ [-128, 127] → dequantize → [-1, 1] (tanh range)
// Then rescale to physical charging power:
//   P_charge = action_fp32 * P_max  where P_max = 6.6 kW (EV charger)
// On ESP32 this is done in main.cpp after inference.
constexpr float kPowerMaxKW = 6.6f;   // Maximum EV charging power (kW)
constexpr float kSoCMin     = 0.10f;  // SoC safety lower bound
constexpr float kSoCMax     = 0.95f;  // SoC safety upper bound

// ── ZOH Multi-Rate Control (Section 3.5) ────────────────────────────────────
// Inference frequency: 1 call per hour (= 1 control cycle)
// Action held for: 4 × 15-min timesteps (Zero-Order Hold)
// Total control horizon: 24 decisions per day
constexpr int kZOHCycles         = 4;     // 15-min steps per NN decision
constexpr int kStepsPerDay       = 24;    // NN calls per day
constexpr int kMsPerControlCycle = 900000; // 15 min in milliseconds

// ── Logging ──────────────────────────────────────────────────────────────────
#define LOG_LATENCY_MS    true   // Print inference latency per call
#define LOG_SRAM_USAGE    true   // Print estimated SRAM after each inference
#define LOG_ACTION_VALUE  true   // Print raw INT8 + dequantized action

// ── Model binary (defined in src/model_int8.cc) ──────────────────────────────
extern const unsigned char g_tide_ppo_int8[];
extern const unsigned int  g_tide_ppo_int8_len;

#endif  // MODEL_SETTINGS_H
