// tflm_utils.h
// =============================================================================
// TFLM interpreter initialization helpers for TiDE-PPO INT8 actor.
//
// Key design decisions:
//   1. MicroMutableOpResolver (NOT AllOpsResolver) — registers ONLY the ops
//      used by the actor network. This reduces ROM usage by ~200 KB.
//   2. Static tensor arena — no heap allocation, deterministic memory layout.
//   3. alignas(16) for tensor_arena — required by some INT8 SIMD kernels.
//
// Registered ops correspond to the SB3 PPO actor (Linear → Tanh layers):
//   FullyConnected, Tanh, Add, Mul, Quantize, Dequantize, Reshape
//
// Paper: IoTCPS 2026 | ESP32-WROOM-32 @ 240 MHz, TFLM v2.15+
// =============================================================================

#ifndef TFLM_UTILS_H
#define TFLM_UTILS_H

#include <Arduino.h>
#include <TensorFlowLite.h>
#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/micro/micro_mutable_op_resolver.h>
#include <tensorflow/lite/schema/schema_generated.h>
#include "model_settings.h"

// ── Static tensor arena ──────────────────────────────────────────────────────
// alignas(16): required for INT8 SIMD operations on Xtensa LX6 core
// Declared as global (not stack): stack on ESP32 is limited to ~8 KB per task
alignas(16) static uint8_t tensor_arena[kTensorArenaSize];

// ── Op resolver ─────────────────────────────────────────────────────────────
// Number in template = max ops to register (must be ≥ actual count)
// Actor network uses: FullyConnected, Tanh, Reshape, Quantize, Dequantize
// = 5 ops, we reserve 8 for safety
static tflite::MicroMutableOpResolver<8> resolver;

// ── Interpreter (static lifetime) ────────────────────────────────────────────
static tflite::MicroInterpreter* interpreter_ptr = nullptr;
static tflite::MicroInterpreter  interpreter_instance(
    nullptr, resolver, tensor_arena, kTensorArenaSize
);  // Will be re-initialized in init_tflm_interpreter()


/**
 * @brief Initialize the TFLM interpreter with the INT8 model.
 *
 * Call once in setup(). Returns a pointer to the ready interpreter,
 * or nullptr on failure (check Serial for error message).
 *
 * Steps:
 *   1. Verify FlatBuffer schema version
 *   2. Register required ops (minimal resolver, not AllOpsResolver)
 *   3. Instantiate MicroInterpreter with static arena
 *   4. Call AllocateTensors() — must succeed before first Invoke()
 *   5. Print tensor details for verification against model_settings.h
 */
tflite::MicroInterpreter* init_tflm_interpreter() {
    // 1. Load and verify model
    const tflite::Model* model = tflite::GetModel(g_tide_ppo_int8);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        Serial.printf("[TFLM ERROR] Schema version mismatch: model=%d, runtime=%d\n",
                      (int)model->version(), TFLITE_SCHEMA_VERSION);
        Serial.println("  → Requantize with matching TF version or update esp-tflite-micro.");
        return nullptr;
    }

    // 2. Register ops — actor MLP: FullyConnected + Tanh + Reshape + Quant
    resolver.AddFullyConnected();  // Dense layers (INT8 kernel)
    resolver.AddTanh();            // Activation function
    resolver.AddReshape();         // Shape adjustments
    resolver.AddQuantize();        // FP32 → INT8 conversion (at input boundary)
    resolver.AddDequantize();      // INT8 → FP32 conversion (at output boundary)
    resolver.AddMul();             // Used in layer normalization (if any)
    resolver.AddAdd();             // Residual connections (if any)

    // 3. Build interpreter
    static tflite::MicroInterpreter interp(
        model, resolver, tensor_arena, kTensorArenaSize
    );
    interpreter_ptr = &interp;

    // 4. Allocate tensors
    TfLiteStatus alloc_status = interpreter_ptr->AllocateTensors();
    if (alloc_status != kTfLiteOk) {
        size_t used = interpreter_ptr->arena_used_bytes();
        Serial.printf("[TFLM ERROR] AllocateTensors failed. "
                      "Arena used: %zu / %d bytes.\n",
                      used, kTensorArenaSize);
        Serial.printf("  → Increase kTensorArenaSize above %zu bytes.\n", used + 256);
        return nullptr;
    }

    // 5. Print tensor info (for verification against model_settings.h)
    TfLiteTensor* input  = interpreter_ptr->input(0);
    TfLiteTensor* output = interpreter_ptr->output(0);
    size_t arena_used    = interpreter_ptr->arena_used_bytes();

    Serial.printf("[TFLM OK] Model loaded successfully.\n");
    Serial.printf("  Input:  dims=[%d,%d], dtype=%d (8=INT8), "
                  "scale=%.6f, zero_point=%d\n",
                  input->dims->data[0], input->dims->data[1],
                  input->type,
                  input->params.scale, input->params.zero_point);
    Serial.printf("  Output: dims=[%d,%d], dtype=%d (8=INT8), "
                  "scale=%.6f, zero_point=%d\n",
                  output->dims->data[0], output->dims->data[1],
                  output->type,
                  output->params.scale, output->params.zero_point);
    Serial.printf("  Arena:  %zu bytes used / %d allocated (%.1f KB / %.1f KB)\n",
                  arena_used, kTensorArenaSize,
                  arena_used / 1024.0f, kTensorArenaSize / 1024.0f);

    if (arena_used > (size_t)(kTensorArenaSize * 0.95)) {
        Serial.println("[WARN] Tensor arena > 95% full. Consider increasing kTensorArenaSize.");
    }

    return interpreter_ptr;
}


/**
 * @brief Dequantize INT8 output to float32 action.
 *
 * Inverse of quantization: action_fp32 = (int8_val - zero_point) * scale
 * Result is in range [-1, 1] (tanh output), then rescaled to kPowerMaxKW.
 */
inline float dequantize_action(int8_t int8_val,
                                float scale, int32_t zero_point) {
    return (static_cast<float>(int8_val) - static_cast<float>(zero_point)) * scale;
}


/**
 * @brief Quantize float32 observation to INT8.
 *
 * Forward quantization: int8_val = round(fp32_val / scale) + zero_point
 * Clipped to [-128, 127].
 */
inline int8_t quantize_obs(float fp32_val, float scale, int32_t zero_point) {
    int32_t q = static_cast<int32_t>(roundf(fp32_val / scale)) + zero_point;
    return static_cast<int8_t>(q < -128 ? -128 : (q > 127 ? 127 : q));
}

#endif  // TFLM_UTILS_H
