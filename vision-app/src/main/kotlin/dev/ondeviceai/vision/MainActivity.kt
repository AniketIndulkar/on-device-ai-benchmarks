package dev.ondeviceai.vision

import android.app.Activity
import android.os.Bundle
import android.util.Log
import android.view.WindowManager
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import dev.ondeviceai.bench.Classifier
import java.io.File
import java.util.concurrent.Executors

/**
 * Tap a model to run it, or start it from adb (scripts/bench_vision.sh does this):
 *
 *     adb shell am start -S -n dev.ondeviceai.vision/.MainActivity --es variant LITERT_FP32
 *
 * The model stays loaded after the run so that its memory can be read.
 */
class MainActivity : Activity() {
    private val worker = Executors.newSingleThreadExecutor()
    private var model: Classifier? = null
    private lateinit var output: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        output = TextView(this).apply {
            setText(R.string.pick_model)
            setTextIsSelectable(true)
        }
        val column = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(48, 48, 48, 48)
            for (variant in Variant.entries) {
                addView(Button(context).apply {
                    text = variant.label
                    setOnClickListener { start(variant) }
                })
            }
            addView(output)
        }
        setContentView(ScrollView(this).apply {
            fitsSystemWindows = true
            addView(column)
        })
        intent.getStringExtra("variant")?.let { name ->
            if (name == "NONE") Log.i(TAG, "IDLE") else start(Variant.valueOf(name))
        }
    }

    private fun start(variant: Variant) {
        output.text = variant.label
        worker.execute {
            val message = try {
                model?.close()
                val loaded = variant.load(File(getExternalFilesDir(null), "models")).also { model = it }
                val result = runBenchmark(variant, loaded, loadTestImages(assets))
                Log.i(TAG, "RESULT $result")
                result.toString(2)
            } catch (e: Exception) {
                Log.e(TAG, "FAILED ${variant.name}", e)
                "${variant.label} failed: ${e.message}"
            }
            runOnUiThread { output.text = message }
        }
    }

    override fun onDestroy() {
        worker.execute { model?.close() }
        worker.shutdown()
        super.onDestroy()
    }

    private companion object {
        const val TAG = "VisionBench"
    }
}
