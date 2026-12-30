package dev.ondeviceai.vision

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import dev.ondeviceai.bench.Classifier
import org.pytorch.executorch.EValue
import org.pytorch.executorch.Module
import org.pytorch.executorch.Tensor
import java.io.File
import java.nio.FloatBuffer

const val THREADS = 4
private val SHAPE = longArrayOf(1, 3, 224, 224)

/** Every version in the results table, and the file it loads. */
enum class Variant(val label: String, val fileName: String) {
    LITERT_FP32("LiteRT 32-bit", "resnet18_fp32.tflite"),
    LITERT_INT8_WEIGHTS("LiteRT 8-bit weights", "resnet18_int8_weights.tflite"),
    LITERT_INT8("LiteRT 8-bit", "resnet18_int8.tflite"),
    EXECUTORCH_FP32("ExecuTorch 32-bit", "resnet18_fp32.pte"),
    EXECUTORCH_INT8("ExecuTorch 8-bit", "resnet18_int8.pte"),
    ONNX_FP32("ONNX Runtime 32-bit", "resnet18_fp32.onnx"),
    ONNX_INT8("ONNX Runtime 8-bit", "resnet18_int8.onnx"),
    ;

    fun load(modelDir: File): Classifier {
        val path = File(modelDir, fileName).absolutePath
        return when (this) {
            LITERT_FP32, LITERT_INT8_WEIGHTS, LITERT_INT8 -> LiteRtClassifier(path)
            EXECUTORCH_FP32, EXECUTORCH_INT8 -> ExecuTorchClassifier(path)
            ONNX_FP32, ONNX_INT8 -> OnnxClassifier(path)
        }
    }
}

class LiteRtClassifier(path: String) : Classifier {
    private val model = CompiledModel.create(
        path,
        CompiledModel.Options(Accelerator.CPU).apply {
            cpuOptions = CompiledModel.CpuOptions(numThreads = THREADS)
        },
    )
    private val inputs = model.createInputBuffers()
    private val outputs = model.createOutputBuffers()

    override fun classify(image: FloatArray): FloatArray {
        inputs[0].writeFloat(image)
        model.run(inputs, outputs)
        return outputs[0].readFloat()
    }

    override fun close() {
        inputs.forEach { it.close() }
        outputs.forEach { it.close() }
        model.close()
    }
}

class ExecuTorchClassifier(path: String) : Classifier {
    private val module = Module.load(path, Module.LOAD_MODE_MMAP, THREADS)

    override fun classify(image: FloatArray): FloatArray =
        module.forward(EValue.from(Tensor.fromBlob(image, SHAPE)))[0].toTensor().dataAsFloatArray

    override fun close() = module.close()
}

class OnnxClassifier(path: String) : Classifier {
    private val env = OrtEnvironment.getEnvironment()
    private val session = OrtSession.SessionOptions().use { options ->
        options.setIntraOpNumThreads(THREADS)
        env.createSession(path, options)
    }

    override fun classify(image: FloatArray): FloatArray =
        OnnxTensor.createTensor(env, FloatBuffer.wrap(image), SHAPE).use { input ->
            session.run(mapOf("input" to input)).use { result ->
                (result[0] as OnnxTensor).floatBuffer.let { buffer -> FloatArray(buffer.remaining()).also(buffer::get) }
            }
        }

    override fun close() = session.close()
}
