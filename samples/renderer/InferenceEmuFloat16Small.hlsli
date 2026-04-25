/*
 * Half-size (3-layer) FP16 MLP inference with hardcoded constants.
 * Network: 48 -> 32 -> 32 -> 16
 * Uses the same latent sampling as the full model (16 features, 48 input channels).
 * Reuses NtcEvaluateLayerFloat16 from InferenceEmuFloat16.hlsli.
 */

#ifndef NTC_INFERENCE_FLOAT16_SMALL_HLSLI
#define NTC_INFERENCE_FLOAT16_SMALL_HLSLI

#include "InferenceEmuFloat16.hlsli"

static const uint SMALL_INPUT  = 48;
static const uint SMALL_HIDDEN0 = 32;
static const uint SMALL_HIDDEN1 = 32;
static const uint SMALL_OUTPUT  = 16;

static const uint SMALL_LAYER_SIZE_0 = SMALL_HIDDEN0 * 4 + SMALL_HIDDEN0 * SMALL_INPUT * 2;
static const uint SMALL_LAYER_SIZE_1 = SMALL_HIDDEN1 * 4 + SMALL_HIDDEN1 * SMALL_HIDDEN0 * 2;

static const uint SMALL_LAYER0_OFFSET = 0;
static const uint SMALL_LAYER1_OFFSET = SMALL_LAYER0_OFFSET + SMALL_LAYER_SIZE_0;
static const uint SMALL_LAYER2_OFFSET = SMALL_LAYER1_OFFSET + SMALL_LAYER_SIZE_1;

#if REDUCED_OUTPUT
#define NTC_SMALL_OUTPUT_COLUMNS 12
#else
#define NTC_SMALL_OUTPUT_COLUMNS 16
#endif

bool NtcSampleTextureSet_EmuFloat16Small(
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

    float16_t networkInputs[SMALL_INPUT];
    [unroll]
    for (int i = 0; i < SMALL_INPUT / 4; i++)
    {
        float16_t4 v = UnpackInt8x4ToHalf(packedInputs[i]);
        networkInputs[i*4+0] = v.x;
        networkInputs[i*4+1] = v.y;
        networkInputs[i*4+2] = v.z;
        networkInputs[i*4+3] = v.w;
    }

    float16_t hiddenOutput0[SMALL_HIDDEN0];
    NtcEvaluateLayerFloat16<SMALL_INPUT, SMALL_HIDDEN0, false>(
        weightsBuffer, weightsOffset + SMALL_LAYER0_OFFSET,
        networkInputs, hiddenOutput0);

    float16_t hiddenOutput1[SMALL_HIDDEN1];
    NtcEvaluateLayerFloat16<SMALL_HIDDEN0, SMALL_HIDDEN1, false>(
        weightsBuffer, weightsOffset + SMALL_LAYER1_OFFSET,
        hiddenOutput0, hiddenOutput1);

    float16_t networkOutputs[SMALL_OUTPUT];
    NtcEvaluateLayerFloat16<SMALL_HIDDEN1, SMALL_OUTPUT, true, NTC_SMALL_OUTPUT_COLUMNS>(
        weightsBuffer, weightsOffset + SMALL_LAYER2_OFFSET,
        hiddenOutput1, networkOutputs);

    [unroll]
    for (int ch = 0; ch < NTC_SMALL_OUTPUT_COLUMNS; ++ch)
    {
        outputs[ch] = float(networkOutputs[ch]);
        if (convertToLinearColorSpace)
            outputs[ch] = NtcConvertChannelToLinearColorSpace(desc, ch, outputs[ch]);
    }

    return true;
}

#endif
