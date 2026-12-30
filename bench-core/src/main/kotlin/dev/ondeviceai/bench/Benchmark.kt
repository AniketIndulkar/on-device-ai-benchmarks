package dev.ondeviceai.bench

/** Latency of the measured runs, in milliseconds. */
data class Latency(val medianMs: Double, val p90Ms: Double, val minMs: Double, val maxMs: Double)

/**
 * Calls [run] [warmup] times without timing it, then [measured] times with timing.
 *
 * The warmup lets the runtime allocate its buffers and the CPU raise its clock
 * speed. [run] receives an index that keeps counting through both phases, so
 * the caller can rotate through its inputs.
 */
fun benchmark(
    warmup: Int = 10,
    measured: Int = 100,
    nanoTime: () -> Long = System::nanoTime,
    run: (Int) -> Unit,
): Latency {
    require(warmup >= 0 && measured > 0)
    repeat(warmup) { run(it) }
    val times = LongArray(measured) { i ->
        val start = nanoTime()
        run(warmup + i)
        nanoTime() - start
    }
    return summarize(times)
}

fun summarize(nanos: LongArray): Latency {
    val ms = nanos.map { it / 1e6 }.sorted()
    return Latency(percentile(ms, 50.0), percentile(ms, 90.0), ms.first(), ms.last())
}

/** Linear interpolation between the two nearest ranks, the same as NumPy's default. */
fun percentile(sorted: List<Double>, percent: Double): Double {
    require(sorted.isNotEmpty() && percent in 0.0..100.0)
    val rank = percent / 100 * (sorted.size - 1)
    val low = rank.toInt()
    val high = minOf(low + 1, sorted.lastIndex)
    return sorted[low] + (rank - low) * (sorted[high] - sorted[low])
}
