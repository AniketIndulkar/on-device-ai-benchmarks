package dev.ondeviceai.bench

/** One loaded model in one runtime. Input is a normalized 1x3x224x224 image, output is one logit per class. */
interface Classifier : AutoCloseable {
    fun classify(image: FloatArray): FloatArray
}

fun argmax(values: FloatArray): Int = values.indices.maxBy { values[it] }
