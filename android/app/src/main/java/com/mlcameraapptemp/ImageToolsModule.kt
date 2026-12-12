package com.mlcameraapptemp

import android.content.ClipData
import android.content.ClipboardManager
import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Rect
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import androidx.exifinterface.media.ExifInterface
import com.facebook.react.bridge.Arguments
import com.facebook.react.bridge.Promise
import com.facebook.react.bridge.ReactApplicationContext
import com.facebook.react.bridge.ReactContextBaseJavaModule
import com.facebook.react.bridge.ReactMethod
import com.facebook.react.bridge.ReadableArray
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.InputStream
import java.util.concurrent.Executors
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * Native image & utility helpers:
 * - copyToClipboard: copy text via Android ClipboardManager
 * - getImageSize: upright (EXIF-rotated) pixel dimensions for accurate overlay mapping
 * - censorAndSave: blur/pixelate bounding boxes and save straight to Android Gallery (MediaStore)
 */
class ImageToolsModule(private val reactContext: ReactApplicationContext) :
    ReactContextBaseJavaModule(reactContext) {

    private val executor = Executors.newSingleThreadExecutor()

    override fun getName() = "MLImageTools"

    @ReactMethod
    fun copyToClipboard(text: String) {
        val clipboard = reactContext.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
            ?: return
        clipboard.setPrimaryClip(ClipData.newPlainText("ML Camera", text))
    }

    @ReactMethod
    fun getImageSize(uriString: String, promise: Promise) {
        executor.execute {
            try {
                val (w, h) = readUprightBounds(uriString)
                val map = Arguments.createMap()
                map.putInt("width", w)
                map.putInt("height", h)
                promise.resolve(map)
            } catch (e: Throwable) {
                promise.reject("E_SIZE", e.message, e)
            }
        }
    }

    @ReactMethod
    fun censorAndSave(uriString: String, boxes: ReadableArray, style: String, promise: Promise) {
        executor.execute {
            try {
                promise.resolve(runCensor(uriString, boxes, style))
            } catch (e: Throwable) {
                promise.reject("E_CENSOR", e.message, e)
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

    private fun readExifDegrees(uriString: String): Float {
        return try {
            openStream(uriString).use { stream ->
                when (ExifInterface(stream).getAttributeInt(
                    ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL
                )) {
                    ExifInterface.ORIENTATION_ROTATE_90 -> 90f
                    ExifInterface.ORIENTATION_ROTATE_180 -> 180f
                    ExifInterface.ORIENTATION_ROTATE_270 -> 270f
                    else -> 0f
                }
            }
        } catch (_: Throwable) {
            0f
        }
    }

    private fun readUprightBounds(uriString: String): Pair<Int, Int> {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        openStream(uriString).use { BitmapFactory.decodeStream(it, null, bounds) }
        require(bounds.outWidth > 0 && bounds.outHeight > 0) { "Cannot decode image bounds" }
        val degrees = readExifDegrees(uriString)
        return if (degrees == 90f || degrees == 270f) {
            Pair(bounds.outHeight, bounds.outWidth)
        } else {
            Pair(bounds.outWidth, bounds.outHeight)
        }
    }

    private fun runCensor(
        uriString: String,
        boxes: ReadableArray,
        style: String,
    ): com.facebook.react.bridge.WritableMap {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        openStream(uriString).use { BitmapFactory.decodeStream(it, null, bounds) }
        require(bounds.outWidth > 0 && bounds.outHeight > 0) { "Cannot decode image" }

        val degrees = readExifDegrees(uriString)
        val fullW = if (degrees == 90f || degrees == 270f) bounds.outHeight else bounds.outWidth
        val fullH = if (degrees == 90f || degrees == 270f) bounds.outWidth else bounds.outHeight

        var sample = 1
        while (max(bounds.outWidth, bounds.outHeight) / sample > 2560) sample *= 2

        val raw = openStream(uriString).use {
            BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply { inSampleSize = sample })
        } ?: throw IllegalStateException("Cannot decode image")

        val upright = if (degrees == 0f) {
            raw
        } else {
            val rotated = Bitmap.createBitmap(
                raw, 0, 0, raw.width, raw.height, Matrix().apply { postRotate(degrees) }, true
            )
            if (rotated !== raw) raw.recycle()
            rotated
        }

        val mutable = upright.copy(Bitmap.Config.ARGB_8888, true)
        upright.recycle()

        try {
            val scaleX = mutable.width.toFloat() / fullW.toFloat()
            val scaleY = mutable.height.toFloat() / fullH.toFloat()
            val canvas = Canvas(mutable)
            val smooth = style != "pixel"

            for (i in 0 until boxes.size()) {
                val b = boxes.getMap(i) ?: continue
                val bx = b.getDouble("x") * scaleX
                val by = b.getDouble("y") * scaleY
                val bw = b.getDouble("width") * scaleX
                val bh = b.getDouble("height") * scaleY
                if (bw < 4 || bh < 4) continue

                // Pad by 10% for complete privacy coverage around edges
                val padX = bw * 0.10
                val padY = bh * 0.10
                val left = (bx - padX).roundToInt().coerceIn(0, mutable.width - 1)
                val top = (by - padY).roundToInt().coerceIn(0, mutable.height - 1)
                val right = (bx + bw + padX).roundToInt().coerceIn(left + 1, mutable.width)
                val bottom = (by + bh + padY).roundToInt().coerceIn(top + 1, mutable.height)
                val w = right - left
                val h = bottom - top
                if (w < 4 || h < 4) continue

                val crop = Bitmap.createBitmap(mutable, left, top, w, h)
                val divisor = if (smooth) 18 else 14
                val tinyW = max(5, w / divisor)
                val tinyH = max(5, h / divisor)
                val tiny = Bitmap.createScaledBitmap(crop, tinyW, tinyH, smooth)
                crop.recycle()

                val paint = Paint().apply {
                    isFilterBitmap = smooth
                    isAntiAlias = smooth
                }
                val dst = Rect(left, top, right, bottom)
                if (smooth) {
                    // Two-pass downscale/upscale for smooth soft blur
                    val mid = Bitmap.createScaledBitmap(tiny, max(tinyW * 2, w / 6), max(tinyH * 2, h / 6), true)
                    tiny.recycle()
                    canvas.drawBitmap(mid, null, dst, paint)
                    mid.recycle()
                } else {
                    canvas.drawBitmap(tiny, null, dst, paint)
                    tiny.recycle()
                }
            }

            val fileName = "MLCamera_censored_${System.currentTimeMillis()}.jpg"

            // 1. Save a preview copy in app cache for immediate display
            val cacheFile = File(reactContext.cacheDir, fileName)
            FileOutputStream(cacheFile).use { fos ->
                mutable.compress(Bitmap.CompressFormat.JPEG, 92, fos)
            }

            // 2. Save to Android Gallery via MediaStore (Pictures/MLCamera)
            var galleryUriStr = ""
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                val values = ContentValues().apply {
                    put(MediaStore.Images.Media.DISPLAY_NAME, fileName)
                    put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
                    put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/MLCamera")
                    put(MediaStore.Images.Media.IS_PENDING, 1)
                }
                val resolver = reactContext.contentResolver
                val itemUri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
                if (itemUri != null) {
                    resolver.openOutputStream(itemUri)?.use { out ->
                        mutable.compress(Bitmap.CompressFormat.JPEG, 92, out)
                    }
                    values.clear()
                    values.put(MediaStore.Images.Media.IS_PENDING, 0)
                    resolver.update(itemUri, values, null, null)
                    galleryUriStr = itemUri.toString()
                }
            } else {
                @Suppress("DEPRECATION")
                val picDir = File(
                    Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES),
                    "MLCamera",
                )
                picDir.mkdirs()
                val outFile = File(picDir, fileName)
                FileOutputStream(outFile).use { fos ->
                    mutable.compress(Bitmap.CompressFormat.JPEG, 92, fos)
                }
                galleryUriStr = "file://${outFile.absolutePath}"
            }

            val result = Arguments.createMap()
            result.putString("uri", "file://${cacheFile.absolutePath}")
            result.putString("galleryUri", galleryUriStr)
            result.putString("fileName", fileName)
            return result
        } finally {
            mutable.recycle()
        }
    }
}
