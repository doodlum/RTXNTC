/*
 * Emulated dot4add_i8packed variant of NtcForwardShadingPass.
 * Replaces the hardware intrinsic with a software implementation
 * for performance comparison.
 */

#define dot4add_i8packed dot4add_i8packed_emu

int dot4add_i8packed_emu(uint a, uint b, int acc)
{
    int sa = (int)a;
    int sb = (int)b;
    int a0 = (sa << 24) >> 24;
    int a1 = (sa << 16) >> 24;
    int a2 = (sa <<  8) >> 24;
    int a3 = (sa <<  0) >> 24;
    int b0 = (sb << 24) >> 24;
    int b1 = (sb << 16) >> 24;
    int b2 = (sb <<  8) >> 24;
    int b3 = (sb <<  0) >> 24;
    return acc + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
}

#include "NtcForwardShadingPass.hlsl"
