package dev.ondeviceai.bench

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test

class BenchTest {
    @Test
    fun percentilesMatchNumpy() {
        val values = (1..10).map { it.toDouble() }
        assertEquals(5.5, percentile(values, 50.0), 1e-9)
        assertEquals(9.1, percentile(values, 90.0), 1e-9) // numpy.percentile(range(1, 11), 90)
        assertEquals(7.0, percentile(listOf(7.0), 90.0), 1e-9)
    }

    @Test
    fun warmupRunsAreNotTimed() {
        var clock = 0L
        val seen = mutableListOf<Int>()
        val latency = benchmark(warmup = 2, measured = 3, nanoTime = { clock }) { i ->
            seen += i
            clock += if (i < 2) 900_000_000L else 5_000_000L // slow warmup, then 5 ms
        }
        assertEquals(listOf(0, 1, 2, 3, 4), seen)
        assertEquals(Latency(5.0, 5.0, 5.0, 5.0), latency)
    }

    @Test
    fun normalizeSplitsChannelsInRgbOrder() {
        // One red pixel and one blue pixel.
        val out = normalize(intArrayOf(0xFFFF0000.toInt(), 0xFF0000FF.toInt()))
        val expected = floatArrayOf(
            (1f - 0.485f) / 0.229f, (0f - 0.485f) / 0.229f,
            (0f - 0.456f) / 0.224f, (0f - 0.456f) / 0.224f,
            (0f - 0.406f) / 0.225f, (1f - 0.406f) / 0.225f,
        )
        assertArrayEquals(expected, out, 1e-6f)
    }

    @Test
    fun argmaxPicksTheLargest() = assertEquals(1, argmax(floatArrayOf(-2f, 0.5f)))
}
