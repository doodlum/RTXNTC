"""
Extract weight and latent data from half-size _small.ntc files into a packed
binary format that the renderer can load without the NTC library.

Output format (.bin):
  Header (64 bytes = 16 x uint32):
    uint32 magic = 0x4E544353  ("NTCS")
    uint32 imageWidth
    uint32 imageHeight
    uint32 numChannels
    uint32 numColorMips
    uint32 validChannelMask        (all channels valid)
    uint32 channelColorSpaces      (packed 2 bits per channel)
    uint32 latentWidth             (mip 0)
    uint32 latentHeight            (mip 0)
    uint32 latentArraySize         (4 for 16 features)
    uint32 latentMipLevels
    uint32 fp16WeightsSize
    uint32 numFeatures
    uint32 gridSizeScale
    uint32 reserved[2]
  ColorMips (256 bytes = 16 entries x 16 bytes):
    Per entry: int32 neuralMip, float32 positionLod, float32 positionScale, int32 pad
  FP16 weight buffer (fp16WeightsSize bytes):
    Per layer (3 layers):
      float32 bias[outChannels]
      float16 weights[outChannels * inChannels]  (column-major)
  Latent data:
    Per mip (latentMipLevels mips):
      Per layer (latentArraySize layers):
        Raw BGRA4 pixels (width * height * 2 bytes)
"""

import struct
import json
import sys
import os
import numpy as np

SMALL_MLP_LAYERS = [
    (48, 32),  # layer 0: input -> hidden0
    (32, 32),  # layer 1: hidden0 -> hidden1
    (32, 16),  # layer 2: hidden1 -> output
]

HGELU_INVSTEP = 80.0
HGELU_BIAS = -113.0

NTC_MAX_MIPS = 16


def float_to_half(f):
    return int(np.float16(f).view(np.uint16))


def read_ntc_textures(ntc_path):
    """Read texture metadata from an NTC file."""
    with open(ntc_path, "rb") as f:
        sig, ver = struct.unpack("<II", f.read(8))
        json_off, json_sz = struct.unpack("<QQ", f.read(16))
        f.seek(json_off)
        doc = json.loads(f.read(json_sz).rstrip(b"\0"))
    return doc["textures"]


def build_channel_permutation(small_textures, orig_textures, num_output_channels):
    """Build perm where perm[i] = small channel that should become output i (original order)."""
    small_lookup = {t["name"]: (t["firstChannel"], t["numChannels"]) for t in small_textures}
    perm = list(range(num_output_channels))

    for orig_tex in orig_textures:
        name = orig_tex["name"]
        if name in small_lookup:
            orig_first = orig_tex["firstChannel"]
            small_first, small_nc = small_lookup[name]
            nc = min(orig_tex["numChannels"], small_nc)
            for j in range(nc):
                if orig_first + j < num_output_channels:
                    perm[orig_first + j] = small_first + j

    return perm


def extract_small_ntc(ntc_path, out_path, orig_ntc_path=None):
    with open(ntc_path, "rb") as f:
        sig, ver = struct.unpack("<II", f.read(8))
        assert sig == 0x5845544E, f"Bad signature: 0x{sig:08x}"
        json_off, json_sz, bin_off, bin_sz = struct.unpack("<QQQQ", f.read(32))

        f.seek(json_off)
        doc = json.loads(f.read(json_sz).rstrip(b"\0"))

        views = doc["views"]

        def read_view(view_idx):
            v = views[view_idx]
            offset = bin_off + v["offset"]
            size = v["storedSize"]
            comp = v.get("compression", None)
            if comp is not None:
                print(f"  WARNING: view {view_idx} is {comp} compressed, skipping")
                return None
            f.seek(offset)
            return f.read(size)

        # --- Extract Int8 weights and convert to FP16 ---
        int8_mlp = doc["mlpVersions"][0]
        assert len(int8_mlp["layers"]) == 3

        fp16_buf = bytearray()
        for layer_idx, (in_ch, out_ch) in enumerate(SMALL_MLP_LAYERS):
            layer = int8_mlp["layers"][layer_idx]
            assert layer["inputChannels"] == in_ch
            assert layer["outputChannels"] == out_ch

            weights_raw = read_view(layer["weightView"])
            scales_raw = read_view(layer["scaleView"])
            biases_raw = read_view(layer["biasView"])

            weights = np.frombuffer(weights_raw, dtype=np.int8).reshape(out_ch, in_ch)
            scales = np.frombuffer(scales_raw, dtype=np.float32)
            biases = np.frombuffer(biases_raw, dtype=np.int32)

            input_scale = HGELU_INVSTEP if layer_idx > 0 else 1.0

            for col in range(out_ch):
                bias_val = float(biases[col]) * float(scales[col])
                if layer_idx > 0:
                    weight_sum = int(np.sum(weights[col].astype(np.int32)))
                    bias_val += HGELU_BIAS * float(weight_sum) * float(scales[col])
                fp16_buf += struct.pack("<f", bias_val)

            for col in range(out_ch):
                for row in range(in_ch):
                    w_fp16 = float_to_half(
                        float(weights[col, row]) * float(scales[col]) * input_scale
                    )
                    fp16_buf += struct.pack("<H", w_fp16)

        # --- Extract latent textures ---
        latents_info = doc["latents"]
        num_features = doc.get("latentShape", {}).get("numFeatures", 16)
        array_size = num_features // 4

        latent_data = bytearray()
        for mip_idx, lat in enumerate(latents_info):
            w, h = lat["width"], lat["height"]
            for layer_view_idx in lat["layerViews"]:
                data = read_view(layer_view_idx)
                if data is None:
                    expected = w * h * 2
                    print(f"  Filling {expected} zero bytes for compressed mip {mip_idx}")
                    data = b"\0" * expected
                latent_data += data

        # --- Reorder output layer to match original NTC channel order ---
        num_channels = doc["numChannels"]
        if orig_ntc_path and os.path.exists(orig_ntc_path):
            small_textures = doc["textures"]
            orig_textures = read_ntc_textures(orig_ntc_path)
            out_ch = SMALL_MLP_LAYERS[-1][1]
            in_ch = SMALL_MLP_LAYERS[-1][0]
            perm = build_channel_permutation(small_textures, orig_textures, out_ch)

            if perm != list(range(out_ch)):
                print(f"  Channel reorder (orig order): {perm[:num_channels]}")
                last_layer_offset = 0
                for layer_in, layer_out in SMALL_MLP_LAYERS[:-1]:
                    last_layer_offset += layer_out * 4 + layer_out * layer_in * 2

                bias_size = out_ch * 4
                weight_size = out_ch * in_ch * 2
                old_biases = bytes(fp16_buf[last_layer_offset:last_layer_offset + bias_size])
                old_weights = bytes(fp16_buf[last_layer_offset + bias_size:last_layer_offset + bias_size + weight_size])

                for dest in range(out_ch):
                    src = perm[dest] if dest < len(perm) else dest
                    fp16_buf[last_layer_offset + dest * 4:last_layer_offset + (dest + 1) * 4] = old_biases[src * 4:(src + 1) * 4]
                    w_dst = last_layer_offset + bias_size + dest * in_ch * 2
                    w_src_start = src * in_ch * 2
                    fp16_buf[w_dst:w_dst + in_ch * 2] = old_weights[w_src_start:w_src_start + in_ch * 2]

                # Also reorder channel color spaces to match original order
                channels = doc.get("channels", [])
                raw_cs = 0
                for i, ch_info in enumerate(channels):
                    cs = ch_info.get("colorSpace", "Linear")
                    val = 1 if cs == "sRGB" else 0
                    raw_cs |= val << (i * 2)

                channel_color_spaces = 0
                for dest in range(num_channels):
                    src = perm[dest] if dest < len(perm) else dest
                    cs_val = (raw_cs >> (src * 2)) & 3
                    channel_color_spaces |= cs_val << (dest * 2)
            else:
                channels = doc.get("channels", [])
                channel_color_spaces = 0
                for i, ch_info in enumerate(channels):
                    cs = ch_info.get("colorSpace", "Linear")
                    val = 1 if cs == "sRGB" else 0
                    channel_color_spaces |= val << (i * 2)
        else:
            channels = doc.get("channels", [])
            channel_color_spaces = 0
            for i, ch_info in enumerate(channels):
                cs = ch_info.get("colorSpace", "Linear")
                val = 1 if cs == "sRGB" else 0
                channel_color_spaces |= val << (i * 2)

        valid_mask = (1 << num_channels) - 1

        grid_size_scale = doc.get("latentShape", {}).get("gridSizeScale", 4)

        # --- Build colorMips data (16 entries x 16 bytes each = 256 bytes) ---
        color_mips_data = bytearray()
        src_color_mips = doc.get("colorMips", [])
        for i in range(NTC_MAX_MIPS):
            if i < len(src_color_mips):
                cm = src_color_mips[i]
                neural_mip = cm.get("latentMip", -1)
                position_lod = cm.get("positionLod", 0.0)
                position_scale = cm.get("positionScale", 1.0)
            else:
                neural_mip = -1
                position_lod = 0.0
                position_scale = 1.0
            color_mips_data += struct.pack("<iffi", neural_mip, position_lod, position_scale, 0)

        # --- Write output ---
        header = struct.pack(
            "<16I",
            0x4E544353,  # magic
            doc["width"],
            doc["height"],
            num_channels,
            doc["numColorMips"],
            valid_mask,
            channel_color_spaces,
            latents_info[0]["width"],
            latents_info[0]["height"],
            array_size,
            len(latents_info),
            len(fp16_buf),
            num_features,
            grid_size_scale,
            0,
            0,  # reserved
        )

        with open(out_path, "wb") as out:
            out.write(header)
            out.write(color_mips_data)
            out.write(fp16_buf)
            out.write(latent_data)

        total = len(header) + len(color_mips_data) + len(fp16_buf) + len(latent_data)
        print(
            f"  Wrote {out_path}: {total} bytes "
            f"(header={len(header)}, colorMips={len(color_mips_data)}, "
            f"weights={len(fp16_buf)}, latents={len(latent_data)})"
        )


if __name__ == "__main__":
    asset_dir = os.path.join(
        os.path.dirname(__file__),
        "..",
        "assets",
        "models",
        "FlightHelmet",
    )

    materials = [
        "GlassPlasticMat",
        "HoseMat",
        "LeatherPartsMat",
        "LensesMat",
        "MetalPartsMat",
    ]

    for mat in materials:
        ntc_path = os.path.join(asset_dir, f"{mat}_small.ntc")
        orig_path = os.path.join(asset_dir, f"{mat}.ntc")
        out_path = os.path.join(asset_dir, f"{mat}_small.bin")
        if os.path.exists(ntc_path):
            print(f"Extracting {mat}...")
            extract_small_ntc(ntc_path, out_path, orig_path)
        else:
            print(f"Skipping {mat}: {ntc_path} not found")
