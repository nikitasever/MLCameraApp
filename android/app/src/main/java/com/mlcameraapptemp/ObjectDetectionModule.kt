package com.mlcameraapptemp

import android.graphics.Bitmap
import android.graphics.Rect
import android.net.Uri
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
                .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
                .setContourMode(FaceDetectorOptions.CONTOUR_MODE_ALL)
                .setMinFaceSize(0.05f)
                .enableTracking()
                .build()
        )
    }

    private val multiFaceDetector by lazy {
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

    private val faceBiometrics by lazy { FaceBiometricsAnalyzer(reactContext) }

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
    fun detectFaces(uri: String, detailed: Boolean, promise: Promise) {
        executor.execute {
            try {
                promise.resolve(runFaceDetection(uri, detailed))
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

    private fun decodeUpright(uriString: String, maxDim: Int): UprightImage.Frame =
        UprightImage.decode(maxDim) { openStream(uriString) }

    private fun runFaceDetection(uriString: String, detailed: Boolean): com.facebook.react.bridge.WritableArray {
        val frame = decodeUpright(uriString, 1280)
        val bitmap = frame.bitmap
        try {
            val client = if (detailed) faceDetector else multiFaceDetector
            val faces = Tasks.await(client.process(InputImage.fromBitmap(bitmap, 0)))
            val out = Arguments.createArray()
            for (face in faces) {
                out.pushMap(faceBiometrics.analyzeFace(bitmap, face, frame.scaleX, frame.scaleY))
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
