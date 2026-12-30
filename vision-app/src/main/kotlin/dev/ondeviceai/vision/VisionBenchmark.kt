package dev.ondeviceai.vision

import android.content.res.AssetManager
import android.graphics.BitmapFactory
import dev.ondeviceai.bench.Classifier
import dev.ondeviceai.bench.argmax
import dev.ondeviceai.bench.benchmark
import dev.ondeviceai.bench.normalize
import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.abs

private const val SIZE = 224

/** A bundled test image, its true class, and PyTorch's logits for the same pixels. */
class TestImage(val pixels: FloatArray, val label: Int, val pytorch: FloatArray)

fun loadTestImages(assets: AssetManager): List<TestImage> {
    val entries = JSONArray(assets.open("expected.json").bufferedReader().use { it.readText() })
    return List(entries.length()) { i ->
        val entry = entries.getJSONObject(i)
        val bitmap = assets.open("images/${entry.getString("file")}").use(BitmapFactory::decodeStream)
        val argb = IntArray(SIZE * SIZE)
        bitmap.getPixels(argb, 0, SIZE, 0, 0, SIZE, SIZE)
        val logits = entry.getJSONArray("pytorch")
        TestImage(normalize(argb), entry.getInt("label"), FloatArray(logits.length()) { logits.getDouble(it).toFloat() })
    }
}

/** Compares every answer with PyTorch first, then times the model. */
fun runBenchmark(variant: Variant, model: Classifier, images: List<TestImage>): JSONObject {
    val logits = images.map { model.classify(it.pixels) }
    val pairs = images.zip(logits)

    val latency = benchmark { i -> model.classify(images[i % images.size].pixels) }

    return JSONObject()
        .put("variant", variant.name)
        .put("label", variant.label)
        .put("threads", THREADS)
        .put("images", images.size)
        .put("correct", pairs.count { (image, out) -> argmax(out) == image.label })
        .put("same_answer_as_pytorch", pairs.count { (image, out) -> argmax(out) == argmax(image.pytorch) })
        .put("max_logit_diff", pairs.maxOf { (image, out) -> out.indices.maxOf { abs(out[it] - image.pytorch[it]) } })
        .put("median_ms", latency.medianMs)
        .put("p90_ms", latency.p90Ms)
        .put("min_ms", latency.minMs)
        .put("max_ms", latency.maxMs)
}
