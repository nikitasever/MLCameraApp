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
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.google.mlkit.vision.label.ImageLabeling
import com.google.mlkit.vision.label.defaults.ImageLabelerOptions
import com.google.mlkit.vision.objects.ObjectDetection
import com.google.mlkit.vision.objects.defaults.ObjectDetectorOptions
import java.io.FileInputStream
import java.io.InputStream
import java.util.concurrent.Executors

/**
 * On-device ML Kit detectors with cached singleton clients and consistent upright EXIF decoding:
 * - detect: Object Detection (boxes + coarse category) + context-padded Image Labeling
 * - detectFaces: Accurate Face Detection (minFaceSize 0.05, smile & eye open probabilities, head pose)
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

    private val faceDetector by lazy {
        FaceDetection.getClient(
            FaceDetectorOptions.Builder()
                .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
                .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
                .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_NONE)
                .setContourMode(FaceDetectorOptions.CONTOUR_MODE_NONE)
                .setMinFaceSize(0.05f)
                .build()
        )
    }

    // Labels frequently hallucinated by whole-scene labelers on small/dark non-animal crops
    private val animalHallucinations = setOf(
        "Dog", "Cat", "Pet", "Animal", "Mammal", "Carnivore", "Fur", "Snout", "Whiskers"
    )

    override fun getName() = "MLObjectDetection"

    @ReactMethod
    fun detect(uri: String, maxResults: Int, promise: Promise) {
        executor.execute {
            try {
                promise.resolve(runObjectDetection(uri, maxResults))
            } catch (e: Throwable) {
                promise.reject("E_DETECT", e.message, e)
            }
        }
    }

    @ReactMethod
    fun detectFaces(uri: String, promise: Promise) {
        executor.execute {
            try {
                promise.resolve(runFaceDetection(uri))
            } catch (e: Throwable) {
                promise.reject("E_FACES", e.message, e)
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

    private data class DecodedFrame(val bitmap: Bitmap, val scaleX: Double, val scaleY: Double)

    private fun decodeUpright(uriString: String, maxDim: Int): DecodedFrame {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        openStream(uriString).use { BitmapFactory.decodeStream(it, null, bounds) }
        require(bounds.outWidth > 0 && bounds.outHeight > 0) { "Cannot decode image" }

        var sample = 1
        while (maxOf(bounds.outWidth, bounds.outHeight) / sample > maxDim) sample *= 2
        val raw = openStream(uriString).use {
            BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply { inSampleSize = sample })
        } ?: throw IllegalStateException("Cannot decode image")

        val orientation = try {
            openStream(uriString).use { stream ->
                ExifInterface(stream).getAttributeInt(
                    ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL
                )
            }
        } catch (_: Throwable) {
            ExifInterface.ORIENTATION_NORMAL
        }

        val matrix = Matrix()
        var swapsAxes = false
        when (orientation) {
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.setScale(-1f, 1f)
            ExifInterface.ORIENTATION_ROTATE_180 -> matrix.setRotate(180f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> {
                matrix.setRotate(180f)
                matrix.postScale(-1f, 1f)
            }
            ExifInterface.ORIENTATION_TRANSPOSE -> {
                matrix.setRotate(90f)
                matrix.postScale(-1f, 1f)
                swapsAxes = true
            }
            ExifInterface.ORIENTATION_ROTATE_90 -> {
                matrix.setRotate(90f)
                swapsAxes = true
            }
            ExifInterface.ORIENTATION_TRANSVERSE -> {
                matrix.setRotate(270f)
                matrix.postScale(-1f, 1f)
                swapsAxes = true
            }
            ExifInterface.ORIENTATION_ROTATE_270 -> {
                matrix.setRotate(270f)
                swapsAxes = true
            }
        }

        val bitmap = if (matrix.isIdentity) {
            raw
        } else {
            val transformed = Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, matrix, true)
            if (transformed !== raw) raw.recycle()
            transformed
        }

        val fullW = if (swapsAxes) bounds.outHeight else bounds.outWidth
        val fullH = if (swapsAxes) bounds.outWidth else bounds.outHeight
        return DecodedFrame(
            bitmap = bitmap,
            scaleX = fullW.toDouble() / bitmap.width.toDouble(),
            scaleY = fullH.toDouble() / bitmap.height.toDouble(),
        )
    }

    private fun runFaceDetection(uriString: String): com.facebook.react.bridge.WritableArray {
        val frame = decodeUpright(uriString, 1280)
        val bitmap = frame.bitmap
        try {
            val faces = Tasks.await(faceDetector.process(InputImage.fromBitmap(bitmap, 0)))
            val out = Arguments.createArray()
            for (face in faces) {
                val box: Rect = face.boundingBox
                val map = Arguments.createMap()
                map.putDouble("x", box.left * frame.scaleX)
                map.putDouble("y", box.top * frame.scaleY)
                map.putDouble("width", box.width() * frame.scaleX)
                map.putDouble("height", box.height() * frame.scaleY)
                face.smilingProbability?.let { map.putDouble("smilingProbability", it.toDouble()) }
                face.leftEyeOpenProbability?.let { map.putDouble("leftEyeOpenProbability", it.toDouble()) }
                face.rightEyeOpenProbability?.let { map.putDouble("rightEyeOpenProbability", it.toDouble()) }
                map.putDouble("headEulerAngleX", face.headEulerAngleX.toDouble())
                map.putDouble("headEulerAngleY", face.headEulerAngleY.toDouble())
                map.putDouble("headEulerAngleZ", face.headEulerAngleZ.toDouble())
                out.pushMap(map)
            }
            return out
        } finally {
            bitmap.recycle()
        }
    }

    private fun runObjectDetection(uriString: String, maxResults: Int): com.facebook.react.bridge.WritableArray {
        val frame = decodeUpright(uriString, 1280)
        val bitmap = frame.bitmap
        try {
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
                map.putDouble("x", left * frame.scaleX)
                map.putDouble("y", top * frame.scaleY)
                map.putDouble("width", w * frame.scaleX)
                map.putDouble("height", h * frame.scaleY)
                out.pushMap(map)
            }
            return out
        } finally {
            bitmap.recycle()
        }
    }
}
