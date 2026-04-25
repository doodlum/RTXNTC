/*
 * Float16-weight MLP inference for emulated mode with native FP16 math.
 * Weights are pre-scaled float16 (int8_weight * scale folded at load time).
 * Biases stored as float32 for range, promoted to float16 at load.
 * All MLP math runs on the FP16 pipeline (2x throughput on most GPUs).
 *
 * Buffer layout per layer:
 *   float   bias[OUT]              (pre-scaled: int32_bias * scale, as float32)
 *   uint16  weights[OUT * IN]      (pre-scaled: int8_weight * scale, as float16, column-major)
 */

#ifndef NTC_INFERENCE_FLOAT16_HLSLI
#define NTC_INFERENCE_FLOAT16_HLSLI

#include "libntc/shaders/InferenceConstants.h"
#include "libntc/shaders/ColorSpaces.hlsli"
#include "libntc/shaders/Inference.hlsli"

float16_t4 UnpackInt8x4ToHalf(uint packed)
{
    int s = int(packed);
    return float16_t4(
        float16_t((s << 24) >> 24),
        float16_t((s << 16) >> 24),
        float16_t((s <<  8) >> 24),
        float16_t( s        >> 24));
}

static const uint FP16_LAYER_SIZE_0 = NTC_MLP_HIDDEN0_CHANNELS * 4 + NTC_MLP_HIDDEN0_CHANNELS * NTC_MLP_INPUT_CHANNELS * 2;
static const uint FP16_LAYER_SIZE_1 = NTC_MLP_HIDDEN1_CHANNELS * 4 + NTC_MLP_HIDDEN1_CHANNELS * NTC_MLP_HIDDEN0_CHANNELS * 2;
static const uint FP16_LAYER_SIZE_2 = NTC_MLP_HIDDEN2_CHANNELS * 4 + NTC_MLP_HIDDEN2_CHANNELS * NTC_MLP_HIDDEN1_CHANNELS * 2;

static const uint FP16_LAYER0_OFFSET = 0;
static const uint FP16_LAYER1_OFFSET = FP16_LAYER0_OFFSET + FP16_LAYER_SIZE_0;
static const uint FP16_LAYER2_OFFSET = FP16_LAYER1_OFFSET + FP16_LAYER_SIZE_1;
static const uint FP16_LAYER3_OFFSET = FP16_LAYER2_OFFSET + FP16_LAYER_SIZE_2;

template<int IN, int OUT, bool OUTPUT_LAYER, int EVAL_COLS = OUT>
void NtcEvaluateLayerFloat16(
    ByteAddressBuffer weightBuffer,
    uint layerOffset,
    float16_t inputArray[IN],
    out float16_t outputArray[OUT]
)
{
    uint biasBase = layerOffset;
    uint weightBase = layerOffset + OUT * 4;

    [loop]
    for (uint col = 0; col < EVAL_COLS; col++)
    {
        float16_t acc = float16_t(asfloat(weightBuffer.Load(biasBase + col * 4)));
        uint colBase = weightBase + col * IN * 2;

        [unroll]
        for (uint row4 = 0; row4 < IN; row4 += 4)
        {
            float16_t4 inp = float16_t4(inputArray[row4], inputArray[row4+1], inputArray[row4+2], inputArray[row4+3]);
            uint2 packed = weightBuffer.Load2(colBase + row4 * 2);
            float16_t4 w = float16_t4(
                float16_t(f16tof32(packed.x)),
                float16_t(f16tof32(packed.x >> 16)),
                float16_t(f16tof32(packed.y)),
                float16_t(f16tof32(packed.y >> 16)));
            acc += dot(inp, w);
        }

        if (!OUTPUT_LAYER)
            acc = min(acc, float16_t(NTC_HGELU_MAXVALUE)) * saturate(mad(acc, float16_t(0.333333f), float16_t(0.5f)));

        outputArray[col] = acc;
    }
}

#if REDUCED_OUTPUT
#define NTC_FP16_OUTPUT_COLUMNS 12
#else
#define NTC_FP16_OUTPUT_COLUMNS NTC_MLP_OUTPUT_CHANNELS
#endif

bool NtcSampleTextureSet_EmuFloat16(
    NtcTextureSetConstants desc,
    Texture2DArray latentTexture,
    SamplerState latentSampler,
    ByteAddressBuffer weightsBuffer,
    uint weightsOffset,
    int2 texel,
    int mipLevel,
    bool convertToLinearColorSpace,
    inout float outputs[NTC_MLP_OUTPUT_CHANNELS])
{
    uint packedInputs[NTC_MLP_INPUT_CHANNELS / 4];
    if (!NtcPrepareNetworkInputs(desc, latentTexture, latentSampler, texel, mipLevel, packedInputs))
        return false;

    float16_t networkInputs[NTC_MLP_INPUT_CHANNELS];
    [unroll]
    for (int i = 0; i < NTC_MLP_INPUT_CHANNELS / 4; i++)
    {
        float16_t4 v = UnpackInt8x4ToHalf(packedInputs[i]);
        networkInputs[i*4+0] = v.x;
        networkInputs[i*4+1] = v.y;
        networkInputs[i*4+2] = v.z;
        networkInputs[i*4+3] = v.w;
    }

    float16_t hiddenOutput0[NTC_MLP_HIDDEN0_CHANNELS];
    NtcEvaluateLayerFloat16<NTC_MLP_INPUT_CHANNELS, NTC_MLP_HIDDEN0_CHANNELS, false>(
        weightsBuffer, weightsOffset + FP16_LAYER0_OFFSET,
        networkInputs, hiddenOutput0);

    float16_t hiddenOutput1[NTC_MLP_HIDDEN1_CHANNELS];
    NtcEvaluateLayerFloat16<NTC_MLP_HIDDEN0_CHANNELS, NTC_MLP_HIDDEN1_CHANNELS, false>(
        weightsBuffer, weightsOffset + FP16_LAYER1_OFFSET,
        hiddenOutput0, hiddenOutput1);

#if NTC_MLP_LAYERS == 4
    float16_t hiddenOutput2[NTC_MLP_HIDDEN2_CHANNELS];
    NtcEvaluateLayerFloat16<NTC_MLP_HIDDEN1_CHANNELS, NTC_MLP_HIDDEN2_CHANNELS, false>(
        weightsBuffer, weightsOffset + FP16_LAYER2_OFFSET,
        hiddenOutput1, hiddenOutput2);

    float16_t networkOutputs[NTC_MLP_OUTPUT_CHANNELS];
    NtcEvaluateLayerFloat16<NTC_MLP_HIDDEN2_CHANNELS, NTC_MLP_OUTPUT_CHANNELS, true, NTC_FP16_OUTPUT_COLUMNS>(
        weightsBuffer, weightsOffset + FP16_LAYER3_OFFSET,
        hiddenOutput2, networkOutputs);
#else
    float16_t networkOutputs[NTC_MLP_OUTPUT_CHANNELS];
    NtcEvaluateLayerFloat16<NTC_MLP_HIDDEN1_CHANNELS, NTC_MLP_OUTPUT_CHANNELS, true, NTC_FP16_OUTPUT_COLUMNS>(
        weightsBuffer, weightsOffset + FP16_LAYER2_OFFSET,
        hiddenOutput1, networkOutputs);
#endif

    [unroll]
    for (int ch = 0; ch < NTC_FP16_OUTPUT_COLUMNS; ++ch)
    {
        outputs[ch] = float(networkOutputs[ch]);
        if (convertToLinearColorSpace)
            outputs[ch] = NtcConvertChannelToLinearColorSpace(desc, ch, outputs[ch]);
    }

    return true;
}

#endif
