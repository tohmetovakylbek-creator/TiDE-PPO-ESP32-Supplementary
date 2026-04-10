// model_int8.cc — PLACEHOLDER
// =============================================================================
// This file must be REPLACED with the actual INT8 model binary before building.
//
// How to generate:
//   Step 1: Run quantization pipeline:
//     cd ..  (go to TiDE_PPO_Supplementary_2026/)
//     python code/quantize_int8_tflm.py --all
//
//   Step 2: Generate C header from .tflite binary:
//     xxd -i checkpoints/tide_ppo_actor_int8.tflite > esp32_deployment/src/model_int8.cc
//
//   Step 3: Rename arrays in the generated file to match model_settings.h:
//     # In model_int8.cc, change:
//     #   unsigned char tide_ppo_actor_int8_tflite[]  →  g_tide_ppo_int8[]
//     #   unsigned int  tide_ppo_actor_int8_tflite_len  →  g_tide_ppo_int8_len
//     # Add: const, alignas(8), and extern declarations matching model_settings.h
//
//   OR: use quantize_int8_tflm.py --gen-header which does all of the above.
//
// Expected file size after generation: ~15.84 KB (16,220 bytes)
// This matches Table 11a of the paper.
// =============================================================================

#include "model_settings.h"

// ── Stub array (4 bytes, invalid FlatBuffer) ─────────────────────────────────
// AllocateTensors() WILL FAIL with this stub.
// Replace with real model data as described above.
alignas(8) const unsigned char g_tide_ppo_int8[] = {
  0x00, 0x00, 0x00, 0x00  // placeholder — NOT a valid TFLite FlatBuffer
};

const unsigned int g_tide_ppo_int8_len = 4U;  // placeholder — real size ~16220
