package com.mlcameraapptemp

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import androidx.exifinterface.media.ExifInterface
import java.io.InputStream

/** One EXIF coordinate system for detection, previews, 3D and privacy masks. */
internal object UprightImage {
    data class Frame(val bitmap: Bitmap, val fullWidth: Int, val fullHeight: Int) {
        val scaleX: Double get() = fullWidth.toDouble() / bitmap.width
        val scaleY: Double get() = fullHeight.toDouble() / bitmap.height
    }

    private fun orientation(openStream: () -> InputStream): Int = try {
        openStream().use {
            ExifInterface(it).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
        }
    } catch (_: Throwable) {
        // Non-JPEG/malformed streams can throw RuntimeException or IOException in ExifInterface;
        // treat unreadable EXIF consistently as untransformed.
        ExifInterface.ORIENTATION_NORMAL
    }

    private fun rawBounds(openStream: () -> InputStream): Pair<Int, Int> {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        openStream().use { BitmapFactory.decodeStream(it, null, bounds) }
        require(bounds.outWidth > 0 && bounds.outHeight > 0) { "Cannot decode image bounds" }
        return Pair(bounds.outWidth, bounds.outHeight)
    }

    internal fun dimensions(width: Int, height: Int, orientation: Int): Pair<Int, Int> =
        if (orientation in ExifInterface.ORIENTATION_TRANSPOSE..ExifInterface.ORIENTATION_ROTATE_270) {
            Pair(height, width)
        } else {
            Pair(width, height)
        }

    fun readBounds(openStream: () -> InputStream): Pair<Int, Int> {
        val (width, height) = rawBounds(openStream)
        return dimensions(width, height, orientation(openStream))
    }

    /** Takes ownership of raw; the returned bitmap is the only one the caller must recycle. */
    internal fun transform(raw: Bitmap, orientation: Int): Bitmap {
        val matrix = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.setScale(-1f, 1f)
            ExifInterface.ORIENTATION_ROTATE_180 -> matrix.setRotate(180f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.setScale(1f, -1f)
            ExifInterface.ORIENTATION_TRANSPOSE -> {
                matrix.setRotate(90f)
                matrix.postScale(-1f, 1f)
            }
            ExifInterface.ORIENTATION_ROTATE_90 -> matrix.setRotate(90f)
            ExifInterface.ORIENTATION_TRANSVERSE -> {
                matrix.setRotate(270f)
                matrix.postScale(-1f, 1f)
            }
            ExifInterface.ORIENTATION_ROTATE_270 -> matrix.setRotate(270f)
        }
        if (matrix.isIdentity) return raw
        val upright = Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, matrix, false)
        if (upright !== raw) raw.recycle()
        return upright
    }

    fun decode(maxDim: Int, openStream: () -> InputStream): Frame {
        require(maxDim > 0)
        val (rawWidth, rawHeight) = rawBounds(openStream)
        val orientation = orientation(openStream)
        val (fullWidth, fullHeight) = dimensions(rawWidth, rawHeight, orientation)
        var sample = 1
        while (maxOf(rawWidth, rawHeight) / sample > maxDim) sample *= 2
        val raw = openStream().use {
            BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply { inSampleSize = sample })
        } ?: throw IllegalStateException("Cannot decode image")
        return Frame(transform(raw, orientation), fullWidth, fullHeight)
    }
}
