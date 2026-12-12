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
 * ML Kit Object Detection finds boxes, ML Kit Image Labeling names each crop.
 * Boxes are returned in the coordinates of the upright (EXIF-rotated) original image.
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
    private val labeler by lazy { ImageLabeling.getClient(ImageLabelerOptions.DEFAULT_OPTIONS) }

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
        while (maxOf(bounds.outWidth, bounds.outHeight) / sample > 1600) sample *= 2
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
            // Scale factor back to the full-size upright image.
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
                if (w < 8 || h < 8) continue

                var text = obj.labels.maxByOrNull { it.confidence }?.text ?: "Object"
                var confidence = obj.labels.maxByOrNull { it.confidence }?.confidence?.toDouble() ?: 0.5
                var crop: Bitmap? = null
                try {
                    crop = Bitmap.createBitmap(bitmap, left, top, w, h)
                    val best = Tasks.await(labeler.process(InputImage.fromBitmap(crop, 0))).maxByOrNull { it.confidence }
                    if (best != null) {
                        text = best.text
                        confidence = best.confidence.toDouble()
                    }
                } catch (_: Throwable) {
                    // keep the coarse ML Kit category
                } finally {
                    crop?.recycle()
                }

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
