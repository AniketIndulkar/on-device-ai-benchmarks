package dev.ondeviceai.bench

private val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
private val STD = floatArrayOf(0.229f, 0.224f, 0.225f)

/**
 * Turns ARGB pixels into the layout PyTorch trained on: all red values, then
 * all green, then all blue (NCHW), scaled to 0..1 and normalized with the
 * ImageNet mean and standard deviation. Must match python/common.py.
 */
fun normalize(argb: IntArray): FloatArray {
    val out = FloatArray(3 * argb.size)
    for (i in argb.indices) {
        for (channel in 0..2) {
            val byte = argb[i] shr (16 - 8 * channel) and 0xFF
            out[channel * argb.size + i] = (byte / 255f - MEAN[channel]) / STD[channel]
        }
    }
    return out
}
