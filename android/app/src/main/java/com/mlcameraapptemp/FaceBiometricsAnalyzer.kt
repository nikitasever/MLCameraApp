package com.mlcameraapptemp

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.PointF
import android.graphics.Rect
import com.facebook.react.bridge.Arguments
import com.facebook.react.bridge.WritableArray
import com.facebook.react.bridge.WritableMap
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceContour
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Advanced on-device face biometrics analyzer:
 * - Real TFLite neural Age & Gender estimation (UTKFace quantized models, MIT)
 * - Pupil / Iris localization & gaze direction from ML Kit 16-point eye contours
 * - Micro-expression & mouth opening analysis
 * - Experimental facial symmetry %, face shape classification, and attention score
 * - Full face contour export for live neon Face Mesh rendering
 */
class FaceBiometricsAnalyzer(private val context: Context) {

    private val ageInterpreter: Interpreter? by lazy { loadModel("model_age_q.tflite") }
    private val genderInterpreter: Interpreter? by lazy { loadModel("model_gender_q.tflite") }

    private fun loadModel(assetName: String): Interpreter? {
        return try {
            val fd = context.assets.openFd(assetName)
            val buffer: MappedByteBuffer = FileInputStream(fd.fileDescriptor).use { fis ->
                fis.channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
            }
            fd.close()
            val opts = Interpreter.Options().apply { setNumThreads(4) }
            Interpreter(buffer, opts)
        } catch (_: Throwable) {
            null
        }
    }

    private fun bitmapToNormalizedRgbBuffer(src: Bitmap, targetSize: Int): ByteBuffer {
        val scaled = Bitmap.createScaledBitmap(src, targetSize, targetSize, true)
        val pixels = IntArray(targetSize * targetSize)
        scaled.getPixels(pixels, 0, targetSize, 0, 0, targetSize, targetSize)
        if (scaled !== src) scaled.recycle()

        val buf = ByteBuffer.allocateDirect(4 * targetSize * targetSize * 3)
        buf.order(ByteOrder.nativeOrder())
        for (p in pixels) {
            buf.putFloat(((p shr 16) and 0xFF) / 255.0f)
            buf.putFloat(((p shr 8) and 0xFF) / 255.0f)
            buf.putFloat((p and 0xFF) / 255.0f)
        }
        buf.rewind()
        return buf
    }

    private fun cropFaceForModel(bitmap: Bitmap, box: Rect): Bitmap? {
        val padX = (box.width() * 0.14f).roundToInt()
        val padY = (box.height() * 0.18f).roundToInt()
        val left = (box.left - padX).coerceIn(0, bitmap.width - 1)
        val top = (box.top - padY).coerceIn(0, bitmap.height - 1)
        val right = (box.right + padX).coerceIn(left + 1, bitmap.width)
        val bottom = (box.bottom + padY).coerceIn(top + 1, bitmap.height)
        val w = right - left
        val h = bottom - top
        if (w < 16 || h < 16) return null
        return Bitmap.createBitmap(bitmap, left, top, w, h)
    }

    private data class PupilInfo(
        val x: Float,
        val y: Float,
        val normX: Float,
        val normY: Float,
        val radius: Float,
    )

    private fun pointInPolygon(x: Float, y: Float, poly: List<PointF>): Boolean {
        var inside = false
        var j = poly.size - 1
        for (i in poly.indices) {
            val xi = poly[i].x
            val yi = poly[i].y
            val xj = poly[j].x
            val yj = poly[j].y
            val intersect = ((yi > y) != (yj > y)) &&
                (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-6f) + xi)
            if (intersect) inside = !inside
            j = i
        }
        return inside
    }

    /** Locate the dark iris/pupil centroid inside an open eye's 16-point ML Kit contour. */
    private fun detectPupil(
        bitmap: Bitmap,
        eyePoints: List<PointF>?,
        openProb: Float?,
    ): PupilInfo? {
        if (eyePoints == null || eyePoints.size < 6) return null
        if (openProb != null && openProb < 0.25f) return null

        var minX = Float.MAX_VALUE
        var maxX = -Float.MAX_VALUE
        var minY = Float.MAX_VALUE
        var maxY = -Float.MAX_VALUE
        for (p in eyePoints) {
            if (p.x < minX) minX = p.x
            if (p.x > maxX) maxX = p.x
            if (p.y < minY) minY = p.y
            if (p.y > maxY) maxY = p.y
        }
        val ew = maxX - minX
        val eh = maxY - minY
        if (ew < 10f || eh < 4f) return null

        val x0 = minX.toInt().coerceIn(0, bitmap.width - 1)
        val x1 = maxX.roundToInt().coerceIn(x0 + 1, bitmap.width - 1)
        // Skip top 14% of eye height to avoid upper eyelash shadow biasing the centroid
        val y0 = (minY + eh * 0.14f).toInt().coerceIn(0, bitmap.height - 1)
        val y1 = maxY.roundToInt().coerceIn(y0 + 1, bitmap.height - 1)

        val step = max(1, (ew / 28f).toInt())
        val samples = ArrayList<Triple<Int, Int, Float>>(128)
        var y = y0
        while (y <= y1) {
            var x = x0
            while (x <= x1) {
                if (pointInPolygon(x.toFloat(), y.toFloat(), eyePoints)) {
                    val px = bitmap.getPixel(x, y)
                    val lum = 0.299f * Color.red(px) + 0.587f * Color.green(px) + 0.114f * Color.blue(px)
                    samples.add(Triple(x, y, lum))
                }
                x += step
            }
            y += step
        }
        if (samples.size < 6) return null

        samples.sortBy { it.third }
        // Darkest 22% of interior eye pixels correspond to iris + pupil
        val darkCount = max(3, (samples.size * 0.22f).toInt())
        val maxDarkLum = samples[darkCount - 1].third + 1f

        var sumW = 0f
        var sumX = 0f
        var sumY = 0f
        for (i in 0 until darkCount) {
            val (sx, sy, lum) = samples[i]
            val weight = max(1f, maxDarkLum - lum)
            sumW += weight
            sumX += sx * weight
            sumY += sy * weight
        }
        if (sumW <= 0f) return null

        val cx = sumX / sumW
        val cy = sumY / sumW
        val darkArea = darkCount * (step * step).toFloat()
        val estRadius = sqrt(darkArea / PI.toFloat()).coerceIn(eh * 0.25f, eh * 0.65f)

        val normX = ((cx - minX) / ew).coerceIn(0f, 1f)
        val normY = ((cy - minY) / eh).coerceIn(0f, 1f)
        return PupilInfo(cx, cy, normX, normY, estRadius)
    }

    private fun computeMouthOpenRatio(face: Face): Float {
        val upperBottom = face.getContour(FaceContour.UPPER_LIP_BOTTOM)?.points
        val lowerTop = face.getContour(FaceContour.LOWER_LIP_TOP)?.points
        val upperTop = face.getContour(FaceContour.UPPER_LIP_TOP)?.points
        if (upperBottom.isNullOrEmpty() || lowerTop.isNullOrEmpty() || upperTop.isNullOrEmpty()) {
            return 0f
        }
        val uMid = upperBottom[upperBottom.size / 2]
        val lMid = lowerTop[lowerTop.size / 2]
        val gap = max(0f, lMid.y - uMid.y)
        val mouthWidth = abs(upperTop.last().x - upperTop.first().x).coerceAtLeast(1f)
        return (gap / mouthWidth).coerceIn(0f, 1f)
    }

    private fun computeSymmetryPercent(face: Face): Int? {
        val nose = face.getContour(FaceContour.NOSE_BRIDGE)?.points
        val leftEye = face.getContour(FaceContour.LEFT_EYE)?.points
        val rightEye = face.getContour(FaceContour.RIGHT_EYE)?.points
        val faceOval = face.getContour(FaceContour.FACE)?.points
        if (leftEye.isNullOrEmpty() || rightEye.isNullOrEmpty()) return null

        val leCenter = averagePoint(leftEye)
        val reCenter = averagePoint(rightEye)
        val axisX = if (!nose.isNullOrEmpty()) {
            nose.map { it.x }.average().toFloat()
        } else {
            (leCenter.x + reCenter.x) / 2f
        }
        val faceW = face.boundingBox.width().toFloat().coerceAtLeast(1f)
        val faceH = face.boundingBox.height().toFloat().coerceAtLeast(1f)

        val errors = mutableListOf<Float>()
        // 1. Eye horizontal distance from nose axis & vertical alignment
        val dL = abs(axisX - leCenter.x)
        val dR = abs(reCenter.x - axisX)
        errors.add(abs(dL - dR) / faceW)
        errors.add(abs(leCenter.y - reCenter.y) / faceH)

        // 2. Eyebrows symmetry
        val lBrow = face.getContour(FaceContour.LEFT_EYEBROW_TOP)?.points
        val rBrow = face.getContour(FaceContour.RIGHT_EYEBROW_TOP)?.points
        if (!lBrow.isNullOrEmpty() && !rBrow.isNullOrEmpty()) {
            val lbC = averagePoint(lBrow)
            val rbC = averagePoint(rBrow)
            errors.add(abs(abs(axisX - lbC.x) - abs(rbC.x - axisX)) / faceW)
            errors.add(abs(lbC.y - rbC.y) / faceH)
        }

        // 3. Jaw / face oval left vs right width at cheek level
        if (faceOval != null && faceOval.size >= 18) {
            val leftEdge = faceOval.minOf { it.x }
            val rightEdge = faceOval.maxOf { it.x }
            val leftHalf = abs(axisX - leftEdge)
            val rightHalf = abs(rightEdge - axisX)
            errors.add(abs(leftHalf - rightHalf) / faceW)
        }

        // Compensate gently for head yaw so turning slightly doesn't unfairly tank symmetry
        val yawPenaltyReduction = (abs(face.headEulerAngleY) / 45f).coerceIn(0f, 0.45f)
        val meanErr = errors.average().toFloat() * (1f - yawPenaltyReduction)
        val score = ((1f - meanErr * 2.4f) * 100f).roundToInt().coerceIn(68, 99)
        return score
    }

    private fun classifyFaceShape(face: Face): String? {
        val oval = face.getContour(FaceContour.FACE)?.points
        if (oval == null || oval.size < 20) return null
        val minY = oval.minOf { it.y }
        val maxY = oval.maxOf { it.y }
        val minX = oval.minOf { it.x }
        val maxX = oval.maxOf { it.x }
        val height = (maxY - minY).coerceAtLeast(1f)
        val width = (maxX - minX).coerceAtLeast(1f)
        val ratio = height / width

        fun spanAtFraction(frac: Float): Float {
            val targetY = minY + height * frac
            val tol = height * 0.10f
            val band = oval.filter { abs(it.y - targetY) <= tol }
            if (band.size < 2) return width
            return band.maxOf { it.x } - band.minOf { it.x }
        }

        val foreheadW = spanAtFraction(0.22f)
        val cheekW = spanAtFraction(0.50f)
        val jawW = spanAtFraction(0.80f)

        return when {
            ratio > 1.38f -> "Long"
            jawW / cheekW < 0.72f && foreheadW / jawW > 1.18f -> "Heart"
            ratio < 1.15f && jawW / cheekW > 0.84f -> "Square"
            ratio < 1.16f -> "Round"
            else -> "Oval"
        }
    }

    private fun averagePoint(pts: List<PointF>): PointF {
        var sx = 0f
        var sy = 0f
        for (p in pts) {
            sx += p.x
            sy += p.y
        }
        return PointF(sx / pts.size, sy / pts.size)
    }

    private fun pointsToArray(pts: List<PointF>?, scaleX: Double, scaleY: Double, stride: Int = 1): WritableArray? {
        if (pts == null || pts.isEmpty()) return null
        val arr = Arguments.createArray()
        var i = 0
        while (i < pts.size) {
            val pt = Arguments.createMap()
            pt.putDouble("x", pts[i].x * scaleX)
            pt.putDouble("y", pts[i].y * scaleY)
            arr.pushMap(pt)
            i += stride
        }
        return arr
    }

    fun analyzeFace(
        bitmap: Bitmap,
        face: Face,
        scaleX: Double,
        scaleY: Double,
    ): WritableMap {
        val box = face.boundingBox
        val map = Arguments.createMap()
        map.putDouble("x", box.left * scaleX)
        map.putDouble("y", box.top * scaleY)
        map.putDouble("width", box.width() * scaleX)
        map.putDouble("height", box.height() * scaleY)
        face.trackingId?.let { map.putInt("trackingId", it) }

        val smile = face.smilingProbability
        val leftOpen = face.leftEyeOpenProbability
        val rightOpen = face.rightEyeOpenProbability
        smile?.let { map.putDouble("smilingProbability", it.toDouble()) }
        leftOpen?.let { map.putDouble("leftEyeOpenProbability", it.toDouble()) }
        rightOpen?.let { map.putDouble("rightEyeOpenProbability", it.toDouble()) }

        val rotX = face.headEulerAngleX
        val rotY = face.headEulerAngleY
        val rotZ = face.headEulerAngleZ
        map.putDouble("headEulerAngleX", rotX.toDouble())
        map.putDouble("headEulerAngleY", rotY.toDouble())
        map.putDouble("headEulerAngleZ", rotZ.toDouble())

        // 1. Real neural Age & Gender estimation (TFLite UTKFace models)
        val crop = cropFaceForModel(bitmap, box)
        if (crop != null) {
            try {
                ageInterpreter?.let { interp ->
                    val input = bitmapToNormalizedRgbBuffer(crop, 200)
                    val out = Array(1) { FloatArray(1) }
                    interp.run(input, out)
                    val estAge = (out[0][0] * 116f).roundToInt().coerceIn(1, 99)
                    map.putInt("estimatedAge", estAge)
                }
            } catch (_: Throwable) {}
            try {
                genderInterpreter?.let { interp ->
                    val input = bitmapToNormalizedRgbBuffer(crop, 128)
                    val out = Array(1) { FloatArray(2) }
                    interp.run(input, out)
                    val maleProb = out[0][0]
                    val femaleProb = out[0][1]
                    val isMale = maleProb >= femaleProb
                    map.putString("estimatedGender", if (isMale) "Male" else "Female")
                    map.putDouble("genderConfidence", max(maleProb, femaleProb).toDouble())
                }
            } catch (_: Throwable) {}
            crop.recycle()
        }

        // 2. Pupil / Iris localization & Gaze direction
        val leftEyePts = face.getContour(FaceContour.LEFT_EYE)?.points
        val rightEyePts = face.getContour(FaceContour.RIGHT_EYE)?.points
        val leftPupil = detectPupil(bitmap, leftEyePts, leftOpen)
        val rightPupil = detectPupil(bitmap, rightEyePts, rightOpen)

        fun putPupil(key: String, p: PupilInfo) {
            val pm = Arguments.createMap()
            pm.putDouble("x", p.x * scaleX)
            pm.putDouble("y", p.y * scaleY)
            pm.putDouble("normX", p.normX.toDouble())
            pm.putDouble("normY", p.normY.toDouble())
            pm.putDouble("radius", p.radius * ((scaleX + scaleY) / 2.0))
            map.putMap(key, pm)
        }
        leftPupil?.let { putPupil("leftPupil", it) }
        rightPupil?.let { putPupil("rightPupil", it) }

        val validPupils = listOfNotNull(leftPupil, rightPupil)
        var gazeDir = "Unknown"
        var gazeCentered = true
        if (validPupils.isNotEmpty()) {
            val avgNx = validPupils.map { it.normX }.average().toFloat()
            val avgNy = validPupils.map { it.normY }.average().toFloat()
            gazeDir = when {
                avgNx < 0.40f -> "Left"
                avgNx > 0.60f -> "Right"
                avgNy < 0.35f -> "Up"
                avgNy > 0.66f -> "Down"
                else -> "Center"
            }
            gazeCentered = gazeDir == "Center"
        } else if (leftOpen != null && rightOpen != null && leftOpen < 0.35f && rightOpen < 0.35f) {
            gazeDir = "Eyes Closed"
            gazeCentered = false
        }
        map.putString("gazeDirection", gazeDir)

        // 3. Mouth opening & Micro-expression classification
        val mouthOpen = computeMouthOpenRatio(face)
        map.putDouble("mouthOpenRatio", mouthOpen.toDouble())

        val expression = when {
            leftOpen != null && rightOpen != null && leftOpen < 0.35f && rightOpen < 0.35f ->
                if (mouthOpen > 0.35f) "Yawning" else "Sleepy"
            leftOpen != null && rightOpen != null && abs(leftOpen - rightOpen) > 0.45f &&
                min(leftOpen, rightOpen) < 0.32f && max(leftOpen, rightOpen) > 0.65f ->
                if (leftOpen < rightOpen) "Wink L" else "Wink R"
            mouthOpen > 0.38f && (smile == null || smile < 0.45f) ->
                if (leftOpen != null && rightOpen != null && (leftOpen + rightOpen) / 2f < 0.60f) "Yawning" else "Surprised"
            smile != null && smile >= 0.72f && mouthOpen > 0.16f -> "Laughing"
            smile != null && smile >= 0.55f -> "Smiling"
            mouthOpen > 0.18f -> "Speaking"
            else -> "Neutral"
        }
        map.putString("expression", expression)

        // 4. Experimental biometrics: Symmetry %, Face shape, Attention score
        computeSymmetryPercent(face)?.let { map.putInt("symmetryScore", it) }
        classifyFaceShape(face)?.let { map.putString("faceShape", it) }

        var attention = 100f
        attention -= min(45f, abs(rotY) * 1.4f)
        attention -= min(30f, abs(rotX) * 1.2f)
        if (!gazeCentered) attention -= 18f
        if (leftOpen != null && rightOpen != null) {
            val avgEye = (leftOpen + rightOpen) / 2f
            if (avgEye < 0.35f) attention -= 50f
            else if (avgEye < 0.60f) attention -= 20f
        }
        map.putInt("attentionScore", attention.roundToInt().coerceIn(0, 100))

        // 5. Face contours for live cyberpunk Face Mesh overlay
        val contours = Arguments.createMap()
        pointsToArray(face.getContour(FaceContour.FACE)?.points, scaleX, scaleY, stride = 2)
            ?.let { contours.putArray("face", it) }
        pointsToArray(leftEyePts, scaleX, scaleY, stride = 2)
            ?.let { contours.putArray("leftEye", it) }
        pointsToArray(rightEyePts, scaleX, scaleY, stride = 2)
            ?.let { contours.putArray("rightEye", it) }
        pointsToArray(face.getContour(FaceContour.LEFT_EYEBROW_TOP)?.points, scaleX, scaleY)
            ?.let { contours.putArray("leftEyebrow", it) }
        pointsToArray(face.getContour(FaceContour.RIGHT_EYEBROW_TOP)?.points, scaleX, scaleY)
            ?.let { contours.putArray("rightEyebrow", it) }
        pointsToArray(face.getContour(FaceContour.NOSE_BRIDGE)?.points, scaleX, scaleY)
            ?.let { contours.putArray("nose", it) }
        pointsToArray(face.getContour(FaceContour.UPPER_LIP_TOP)?.points, scaleX, scaleY, stride = 2)
            ?.let { contours.putArray("upperLip", it) }
        pointsToArray(face.getContour(FaceContour.LOWER_LIP_BOTTOM)?.points, scaleX, scaleY, stride = 2)
            ?.let { contours.putArray("lowerLip", it) }
        map.putMap("contours", contours)

        return map
    }
}
