package com.mlcameraapptemp

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.graphics.Rect
import android.net.Uri
import androidx.exifinterface.media.ExifInterface
import com.facebook.react.bridge.Arguments
import com.facebook.react.bridge.Promise
import com.facebook.react.bridge.ReactApplicationContext
import com.facebook.react.bridge.ReactContextBaseJavaModule
import com.facebook.react.bridge.ReactMethod
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.label.ImageLabeling
import com.google.mlkit.vision.label.defaults.ImageLabelerOptions
import com.google.mlkit.vision.objects.ObjectDetection
import com.google.mlkit.vision.objects.defaults.ObjectDetectorOptions
import java.io.FileInputStream
import java.io.InputStream
import java.util.concurrent.Executors

/**
 * On-device object detection with bounding boxes:
 * ML Kit Object Detection finds boxes + coarse categories, and ML Kit Image Labeling
 * refines each context-padded crop when confidence is high and consistent.
 */
class ObjectDetectionModule(private val reactContext: ReactApplicationContext) :
    ReactContextBaseJavaModule(reactContext) {

    private val executor = Executors.newSingleThreadExecutor()

    private val detector by lazy {
        ObjectDetection.getClient(
            ObjectDetectorOptions.Builder()
                .setDetectorMode(ObjectDetectorOptions.SINGLE_IMAGE_MODE)
                .enableMultipleObjects()
                .enableClassification()
                .build()
        )
    }
    private val labeler by lazy {
        ImageLabeling.getClient(
            ImageLabelerOptions.Builder()
                .setConfidenceThreshold(0.70f)
                .build()
        )
    }

    // Labels frequently hallucinated by whole-scene labelers on small/dark non-animal crops
    private val animalHallucinations = setOf("Dog", "Cat", "Pet", "Animal", "Mammal", "Carnivore", "Fur", "Snout", "Whiskers")

    override fun getName() = "MLObjectDetection"

    @ReactMethod
    fun detect(uri: String, maxResults: Int, promise: Promise) {
        executor.execute {
            try {
                promise.resolve(run(uri, maxResults))
            } catch (e: Throwable) {
                promise.reject("E_DETECT", e.message, e)
            }
        }
    }

    private fun openStream(uriString: String): InputStream {
        return if (uriString.startsWith("content://")) {
            reactContext.contentResolver.openInputStream(Uri.parse(uriString))
                ?: throw IllegalStateException("Cannot open URI: $uriString")
        } else {
            FileInputStream(uriString.removePrefix("file://"))
        }
    }

    private fun run(uriString: String, maxResults: Int): com.facebook.react.bridge.WritableArray {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        openStream(uriString).use { BitmapFactory.decodeStream(it, null, bounds) }
        require(bounds.outWidth > 0) { "Cannot decode image" }

        var sample = 1
        while (maxOf(bounds.outWidth, bounds.outHeight) / sample > 1280) sample *= 2
        val raw = openStream(uriString).use {
            BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply { inSampleSize = sample })
        } ?: throw IllegalStateException("Cannot decode image")

        val degrees = openStream(uriString).use { stream ->
            when (ExifInterface(stream).getAttributeInt(
                ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL
            )) {
                ExifInterface.ORIENTATION_ROTATE_90 -> 90f
                ExifInterface.ORIENTATION_ROTATE_180 -> 180f
                ExifInterface.ORIENTATION_ROTATE_270 -> 270f
                else -> 0f
            }
        }
        val bitmap = if (degrees == 0f) {
            raw
        } else {
            val rotated = Bitmap.createBitmap(
                raw, 0, 0, raw.width, raw.height, Matrix().apply { postRotate(degrees) }, true
            )
            if (rotated !== raw) raw.recycle()
            rotated
        }

        try {
            val fullWidth = if (degrees == 90f || degrees == 270f) bounds.outHeight else bounds.outWidth
            val scale = fullWidth.toFloat() / bitmap.width

            val objects = Tasks.await(detector.process(InputImage.fromBitmap(bitmap, 0)))
            val out = Arguments.createArray()

            for (obj in objects.sortedByDescending { it.boundingBox.width() * it.boundingBox.height() }.take(maxResults)) {
                val box: Rect = obj.boundingBox
                val left = box.left.coerceIn(0, bitmap.width - 1)
                val top = box.top.coerceIn(0, bitmap.height - 1)
                val w = box.width().coerceAtMost(bitmap.width - left)
                val h = box.height().coerceAtMost(bitmap.height - top)
                if (w < 24 || h < 24) continue

                val coarse = obj.labels.maxByOrNull { it.confidence }
                var text: String? = coarse?.text
                var confidence: Double = coarse?.confidence?.toDouble() ?: 0.0

                // Pad crop by 20% for visual context before running the scene labeler
                val padX = (w * 0.20f).toInt()
                val padY = (h * 0.20f).toInt()
                val cLeft = (left - padX).coerceIn(0, bitmap.width - 1)
                val cTop = (top - padY).coerceIn(0, bitmap.height - 1)
                val cRight = (left + w + padX).coerceIn(cLeft + 1, bitmap.width)
                val cBottom = (top + h + padY).coerceIn(cTop + 1, bitmap.height)

                var crop: Bitmap? = null
                try {
                    crop = Bitmap.createBitmap(bitmap, cLeft, cTop, cRight - cLeft, cBottom - cTop)
                    val labels = Tasks.await(labeler.process(InputImage.fromBitmap(crop, 0)))
                    val isNonAnimalCoarse = coarse?.text in setOf("Plant", "Home good", "Food", "Fashion good", "Place")
                    val candidate = labels
                        .filter { !(isNonAnimalCoarse && it.text in animalHallucinations && it.confidence < 0.90f) }
                        .maxByOrNull { it.confidence }

                    if (candidate != null && candidate.confidence >= 0.72f) {
                        text = candidate.text
                        confidence = candidate.confidence.toDouble()
                    }
                } catch (_: Throwable) {
                    // Keep the coarse ML Kit category if labeling fails
                } finally {
                    crop?.recycle()
                }

                // Skip noisy unlabeled background boxes
                if (text == null || confidence <= 0.0) continue

                val map = Arguments.createMap()
                map.putString("label", text)
                map.putDouble("confidence", confidence)
                map.putDouble("x", left * scale.toDouble())
                map.putDouble("y", top * scale.toDouble())
                map.putDouble("width", w * scale.toDouble())
                map.putDouble("height", h * scale.toDouble())
                out.pushMap(map)
            }
            return out
        } finally {
            bitmap.recycle()
        }
    }
}
