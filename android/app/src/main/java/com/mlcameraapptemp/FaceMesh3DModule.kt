package com.mlcameraapptemp

import android.app.Activity
import android.content.ContentValues
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Color
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import com.facebook.react.bridge.Arguments
import com.facebook.react.bridge.BaseActivityEventListener
import com.facebook.react.bridge.Promise
import com.facebook.react.bridge.ReactApplicationContext
import com.facebook.react.bridge.ReactContextBaseJavaModule
import com.facebook.react.bridge.ReactMethod
import com.facebook.react.bridge.ReadableArray
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.InputStream
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.asin
import kotlin.math.atan2
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * MediaPipe 478-point 3D Face Mesh + 52 ARKit Blendshapes + Photo RGB sampling +
 * High-Density (Std / HD / Ultra Loop Subdivision) Smooth-Normal Colored Wavefront .OBJ export.
 */
class FaceMesh3DModule(private val reactContext: ReactApplicationContext) :
    ReactContextBaseJavaModule(reactContext) {

    private val executor = Executors.newSingleThreadExecutor()
    private val tddfaEngine: Tddfa3DMMEngine by lazy { Tddfa3DMMEngine(reactContext) }
    private var pendingObjectScanPromise: Promise? = null

    companion object {
        private const val REQ_OBJECT_SCAN_3D = 49102
    }

    init {
        reactContext.addActivityEventListener(object : BaseActivityEventListener() {
            override fun onActivityResult(
                activity: Activity,
                requestCode: Int,
                resultCode: Int,
                data: Intent?,
            ) {
                if (requestCode != REQ_OBJECT_SCAN_3D) return
                val p = pendingObjectScanPromise ?: return
                pendingObjectScanPromise = null

                if (resultCode == Activity.RESULT_OK && data != null) {
                    val meshId = data.getStringExtra(ArObjectScanActivity.EXTRA_MESH_ID)
                    if (meshId.isNullOrEmpty()) {
                        p.reject("E_OBJ_SCAN", "3D-модель не была создана")
                        return
                    }
                    val res = Arguments.createMap().apply {
                        putString("meshId", meshId)
                        putInt("vertexCount", data.getIntExtra(ArObjectScanActivity.EXTRA_VERTEX_COUNT, 0))
                        putInt("triangleCount", data.getIntExtra(ArObjectScanActivity.EXTRA_TRIANGLE_COUNT, 0))
                        putInt("framesFused", data.getIntExtra(ArObjectScanActivity.EXTRA_FRAMES_FUSED, 0))
                        putInt("coveragePct", data.getIntExtra(ArObjectScanActivity.EXTRA_COVERAGE_PCT, 0))
                        putBoolean("hasTexture", false)
                        putBoolean("fullHead", true)
                        putString("engine", data.getStringExtra(ArObjectScanActivity.EXTRA_ENGINE) ?: "ARCore Depth TSDF")
                        putInt("inferenceMs", data.getIntExtra(ArObjectScanActivity.EXTRA_INFERENCE_MS, 0))
                    }
                    p.resolve(res)
                } else {
                    val err = data?.getStringExtra(ArObjectScanActivity.EXTRA_ERROR)
                    if (!err.isNullOrBlank()) {
                        p.reject("E_OBJ_SCAN", err)
                    } else {
                        p.resolve(null) // user cancelled cleanly
                    }
                }
            }
        })
    }

    private val landmarker: FaceLandmarker by lazy {
        val baseOptions = BaseOptions.builder()
            .setModelAssetPath("face_landmarker.task")
            .build()
        val options = FaceLandmarker.FaceLandmarkerOptions.builder()
            .setBaseOptions(baseOptions)
            .setRunningMode(RunningMode.IMAGE)
            .setNumFaces(1)
            .setMinFaceDetectionConfidence(0.45f)
            .setMinFacePresenceConfidence(0.45f)
            .setOutputFaceBlendshapes(true)
            .setOutputFacialTransformationMatrixes(true)
            .build()
        FaceLandmarker.createFromOptions(reactContext, options)
    }

    override fun getName() = "MLFaceMesh3D"

    @ReactMethod
    fun startObject3DScan(promise: Promise) {
        val activity = reactContext.currentActivity
        if (activity == null) {
            promise.reject("E_NO_ACTIVITY", "Активное окно недоступно")
            return
        }
        if (pendingObjectScanPromise != null) {
            promise.reject("E_BUSY", "3D-сканер уже открыт")
            return
        }
        pendingObjectScanPromise = promise
        try {
            val intent = Intent(activity, ArObjectScanActivity::class.java)
            activity.startActivityForResult(intent, REQ_OBJECT_SCAN_3D)
        } catch (e: Throwable) {
            pendingObjectScanPromise = null
            promise.reject("E_OBJ_SCAN", e.message, e)
        }
    }

    @ReactMethod
    fun analyzeFace3D(uriString: String, promise: Promise) {
        executor.execute {
            try {
                promise.resolve(runAnalyze(uriString))
            } catch (e: Throwable) {
                promise.reject("E_MESH3D", e.message, e)
            }
        }
    }

    @ReactMethod
    fun exportObj(
        landmarks: ReadableArray,
        vertexColors: ReadableArray?,
        hairColor: ReadableArray?,
        aspectRatio: Double,
        fullHead: Boolean,
        depthScale: Double,
        subdivLevels: Int,
        promise: Promise,
    ) {
        executor.execute {
            try {
                promise.resolve(
                    runExportObj(
                        landmarks,
                        vertexColors,
                        hairColor,
                        aspectRatio,
                        fullHead,
                        depthScale,
                        subdivLevels,
                    )
                )
            } catch (e: Throwable) {
                promise.reject("E_EXPORT_OBJ", e.message, e)
            }
        }
    }

    @ReactMethod
    fun lockScanFrame(tag: String, promise: Promise) {
        executor.execute {
            try {
                val safeTag = tag.replace(Regex("[^a-zA-Z0-9_-]"), "").ifEmpty { "front" }
                val src = File(reactContext.cacheDir, "last_face_3d.jpg")
                if (!src.exists()) {
                    promise.resolve(null)
                    return@execute
                }
                val dst = File(reactContext.cacheDir, "scan_${safeTag}_3d.jpg")
                src.copyTo(dst, overwrite = true)
                promise.resolve("file://${dst.absolutePath}")
            } catch (e: Throwable) {
                promise.reject("E_LOCK_SCAN", e.message, e)
            }
        }
    }

    @ReactMethod
    fun reconstructDense3DMM(
        imageUri: String?,
        landmarks: ReadableArray,
        fullHead: Boolean,
        depthScale: Double,
        promise: Promise,
    ) {
        executor.execute {
            try {
                promise.resolve(runReconstructDense3DMM(imageUri, landmarks, fullHead, depthScale))
            } catch (e: Throwable) {
                promise.reject("E_3DMM", e.message, e)
            }
        }
    }

    @ReactMethod
    fun exportDenseModel(
        meshId: String,
        format: String,
        ultraSubdiv: Boolean,
        promise: Promise,
    ) {
        executor.execute {
            try {
                val mesh = DenseHead3DStore.get(meshId)
                    ?: throw IllegalStateException("3DMM mesh expired; please re-open 3D Studio")
                val res = if (format.equals("glb", ignoreCase = true)) {
                    GlbObjExporter.exportGlb(reactContext, mesh, ultraSubdiv)
                } else {
                    GlbObjExporter.exportTexturedObj(reactContext, mesh, ultraSubdiv)
                }
                val map = Arguments.createMap()
                map.putString("fileName", res.fileName)
                map.putString("uri", res.uri)
                map.putInt("vertexCount", res.vertexCount)
                map.putInt("triangleCount", res.triangleCount)
                map.putString("format", res.format)
                map.putInt("companionCount", res.companionFiles.size)
                promise.resolve(map)
            } catch (e: Throwable) {
                promise.reject("E_EXPORT_DENSE", e.message, e)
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

    private fun decodeUpright(uriString: String, maxDim: Int): Bitmap {
        val upright = UprightImage.decode(maxDim) { openStream(uriString) }.bitmap

        return if (upright.config == Bitmap.Config.ARGB_8888) {
            upright
        } else {
            val copy = upright.copy(Bitmap.Config.ARGB_8888, false)
            upright.recycle()
            copy
        }
    }

    /** Sample smoothed 3x3 average RGB in [0..1] around normalized (nx, ny). */
    private fun sampleRgb(bitmap: Bitmap, nx: Float, ny: Float): FloatArray {
        val cx = (nx * (bitmap.width - 1)).roundToInt().coerceIn(0, bitmap.width - 1)
        val cy = (ny * (bitmap.height - 1)).roundToInt().coerceIn(0, bitmap.height - 1)
        var sr = 0f; var sg = 0f; var sb = 0f; var cnt = 0
        for (dy in -1..1) {
            val y = (cy + dy).coerceIn(0, bitmap.height - 1)
            for (dx in -1..1) {
                val x = (cx + dx).coerceIn(0, bitmap.width - 1)
                val p = bitmap.getPixel(x, y)
                sr += Color.red(p)
                sg += Color.green(p)
                sb += Color.blue(p)
                cnt++
            }
        }
        val denom = (cnt * 255f).coerceAtLeast(1f)
        return floatArrayOf(sr / denom, sg / denom, sb / denom)
    }

    private fun runAnalyze(uriString: String): com.facebook.react.bridge.WritableMap? {
        val bitmap = decodeUpright(uriString, 960)
        try {
            val mpImage = BitmapImageBuilder(bitmap).build()
            val result = landmarker.detect(mpImage)
            val allFaces = result.faceLandmarks()
            if (allFaces.isEmpty()) return null

            val lms = allFaces[0]
            val out = Arguments.createMap()
            out.putInt("imageWidth", bitmap.width)
            out.putInt("imageHeight", bitmap.height)
            out.putInt("landmarkCount", lms.size)

            // Cache upright face frame so 3D Studio can immediately run 3DDFA-V2 3DMM even after temp camera file cleanup
            try {
                val snapFile = File(reactContext.cacheDir, "last_face_3d.jpg")
                FileOutputStream(snapFile).use { fos ->
                    bitmap.compress(Bitmap.CompressFormat.JPEG, 94, fos)
                }
                out.putString("sourceImageUri", "file://${snapFile.absolutePath}")
            } catch (_: Throwable) {
                out.putString("sourceImageUri", uriString)
            }

            val flat = Arguments.createArray()
            val colors = Arguments.createArray()
            for (lm in lms) {
                flat.pushDouble(lm.x().toDouble())
                flat.pushDouble(lm.y().toDouble())
                flat.pushDouble(lm.z().toDouble())
                val rgb = sampleRgb(bitmap, lm.x(), lm.y())
                colors.pushDouble(rgb[0].toDouble())
                colors.pushDouble(rgb[1].toDouble())
                colors.pushDouble(rgb[2].toDouble())
            }
            out.putArray("landmarks", flat)
            out.putArray("vertexColors", colors)

            // Sample hair / upper scalp tone slightly above top-of-forehead #10
            if (lms.size >= 153) {
                val top = lms[10]
                val chin = lms[152]
                val hairX = (top.x() + (top.x() - chin.x()) * 0.28f).coerceIn(0.02f, 0.98f)
                val hairY = (top.y() + (top.y() - chin.y()) * 0.28f).coerceIn(0.02f, 0.98f)
                val hRgb = sampleRgb(bitmap, hairX, hairY)
                val hArr = Arguments.createArray()
                hArr.pushDouble(hRgb[0].toDouble())
                hArr.pushDouble(hRgb[1].toDouble())
                hArr.pushDouble(hRgb[2].toDouble())
                out.putArray("hairColor", hArr)
            }

            // 52 ARKit-compatible facial muscle blendshapes
            val blendMap = Arguments.createMap()
            val bsOpt = result.faceBlendshapes()
            if (bsOpt.isPresent && bsOpt.get().isNotEmpty()) {
                for (cat in bsOpt.get()[0]) {
                    val name = cat.categoryName()
                    if (name.isNotEmpty() && name != "_neutral") {
                        blendMap.putDouble(name, cat.score().toDouble())
                    }
                }
            }
            out.putMap("blendshapes", blendMap)

            // 3D Head Pose from 4x4 transformation matrix
            val poseMap = Arguments.createMap()
            val matOpt = result.facialTransformationMatrixes()
            if (matOpt.isPresent && matOpt.get().isNotEmpty()) {
                val m = matOpt.get()[0]
                if (m.size >= 16) {
                    val matArr = Arguments.createArray()
                    for (v in m) matArr.pushDouble(v.toDouble())
                    out.putArray("matrix", matArr)

                    val r00 = m[0].toDouble()
                    val r10 = m[1].toDouble()
                    val r20 = m[2].toDouble()
                    val r21 = m[6].toDouble()
                    val r22 = m[10].toDouble()
                    val pitch = Math.toDegrees(atan2(r21, r22))
                    val yaw = Math.toDegrees(asin((-r20).coerceIn(-1.0, 1.0)))
                    val roll = Math.toDegrees(atan2(r10, r00))
                    poseMap.putDouble("yaw", yaw)
                    poseMap.putDouble("pitch", pitch)
                    poseMap.putDouble("roll", roll)
                }
            }
            out.putMap("pose", poseMap)

            // Individual 3D facial geometry measurements
            if (lms.size >= 478) {
                val aspect = bitmap.height.toDouble() / bitmap.width.toDouble()
                fun dist3D(i: Int, j: Int): Double {
                    val a = lms[i]; val b = lms[j]
                    val dx = (a.x() - b.x()).toDouble()
                    val dy = (a.y() - b.y()).toDouble() * aspect
                    val dz = (a.z() - b.z()).toDouble()
                    return sqrt(dx * dx + dy * dy + dz * dz)
                }

                val faceWidth = dist3D(234, 454).coerceAtLeast(1e-4)
                val faceHeight = dist3D(10, 152).coerceAtLeast(1e-4)
                val geom = Arguments.createMap()
                geom.putDouble("faceRatio", faceHeight / faceWidth)
                geom.putDouble("eyeWidthL", dist3D(33, 133) / faceWidth)
                geom.putDouble("eyeWidthR", dist3D(362, 263) / faceWidth)
                geom.putDouble("eyeOpenL", dist3D(159, 145) / dist3D(33, 133).coerceAtLeast(1e-4))
                geom.putDouble("eyeOpenR", dist3D(386, 374) / dist3D(362, 263).coerceAtLeast(1e-4))
                geom.putDouble("ipdRatio", dist3D(468, 473) / faceWidth)
                geom.putDouble("noseLength", dist3D(168, 2) / faceHeight)
                geom.putDouble("noseWidth", dist3D(129, 358) / faceWidth)
                val cheekZ = (lms[234].z() + lms[454].z()) / 2.0
                geom.putDouble("noseDepth", abs(cheekZ - lms[1].z()) / faceWidth)
                // Horizontal nose projection vs cheek midpoint (used for 3-angle profile calibration)
                val cheekX = (lms[234].x() + lms[454].x()) / 2.0
                geom.putDouble("profileProjection", abs(lms[1].x() - cheekX) / faceHeight)
                geom.putDouble("mouthWidth", dist3D(61, 291) / faceWidth)
                geom.putDouble("mouthOpen", dist3D(13, 14) / dist3D(61, 291).coerceAtLeast(1e-4))
                geom.putDouble("jawWidth", dist3D(172, 397) / faceWidth)
                out.putMap("geometry", geom)
            }

            return out
        } finally {
            bitmap.recycle()
        }
    }

    private fun runExportObj(
        landmarks: ReadableArray,
        vertexColors: ReadableArray?,
        hairColor: ReadableArray?,
        aspectRatio: Double,
        fullHead: Boolean,
        depthScale: Double,
        subdivLevels: Int,
    ): com.facebook.react.bridge.WritableMap {
        val raw = FloatArray(landmarks.size())
        for (i in 0 until landmarks.size()) raw[i] = landmarks.getDouble(i).toFloat()

        val vCols = if (vertexColors != null && vertexColors.size() > 0) {
            FloatArray(vertexColors.size()) { vertexColors.getDouble(it).toFloat() }
        } else null
        val hCol = if (hairColor != null && hairColor.size() >= 3) {
            floatArrayOf(
                hairColor.getDouble(0).toFloat(),
                hairColor.getDouble(1).toFloat(),
                hairColor.getDouble(2).toFloat(),
            )
        } else null

        val clampedSubdiv = subdivLevels.coerceIn(0, 2)
        val mesh = FullHead3DBuilder.buildCenteredMesh(
            landmarks = raw,
            aspectHeightOverWidth = aspectRatio.toFloat(),
            includeFullHead = fullHead,
            vertexColors = vCols,
            hairColor = hCol,
            depthScale = depthScale.toFloat(),
            subdivLevels = clampedSubdiv,
        )
        val count = mesh.vx.size

        // Convert Y-down -> Y-up for standard 3D OBJ space and compute smooth vertex normals
        val yUp = FloatArray(count) { -mesh.vy[it] }
        // Flipping Y flips handedness, so swap (b, c) when computing normals & writing faces
        val objTris = Array(mesh.triangles.size) { idx ->
            val t = mesh.triangles[idx]
            intArrayOf(t[0], t[2], t[1])
        }
        val (nx, ny, nz) = FullHead3DBuilder.computeSmoothNormals(mesh.vx, yUp, mesh.vz, objTris)

        val qualityTag = when (clampedSubdiv) {
            2 -> "Ultra"
            1 -> "HD"
            else -> "Std"
        }
        val sb = StringBuilder(count * 80 + objTris.size * 28)
        sb.append("# ML Camera 3D ${if (fullHead) "Full Head" else "Face"} Mesh ($qualityTag, ${count}v, ${objTris.size}f)\n")
        sb.append("o FaceHead3D_$qualityTag\n")
        sb.append("s 1\n")

        // Vertices with per-vertex photo RGB colors (supported by Blender, MeshLab, CloudCompare)
        for (i in 0 until count) {
            sb.append(
                String.format(
                    Locale.US,
                    "v %.5f %.5f %.5f %.4f %.4f %.4f\n",
                    mesh.vx[i], yUp[i], mesh.vz[i],
                    mesh.vr[i], mesh.vg[i], mesh.vb[i],
                )
            )
        }
        // Smooth vertex normals
        for (i in 0 until count) {
            sb.append(String.format(Locale.US, "vn %.5f %.5f %.5f\n", nx[i], ny[i], nz[i]))
        }
        // Smooth-shaded triangles referencing vertex + normal indices
        for (t in objTris) {
            val a = t[0] + 1; val b = t[1] + 1; val c = t[2] + 1
            if (a <= count && b <= count && c <= count) {
                sb.append("f ").append(a).append("//").append(a).append(' ')
                    .append(b).append("//").append(b).append(' ')
                    .append(c).append("//").append(c).append('\n')
            }
        }

        val fileName = "MLCamera_${if (fullHead) "Head3D" else "Face3D"}_${qualityTag}_${System.currentTimeMillis()}.obj"
        val bytes = sb.toString().toByteArray(Charsets.UTF_8)
        var savedUri = ""

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val values = ContentValues().apply {
                put(MediaStore.Downloads.DISPLAY_NAME, fileName)
                put(MediaStore.Downloads.MIME_TYPE, "text/plain")
                put(MediaStore.Downloads.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS)
                put(MediaStore.Downloads.IS_PENDING, 1)
            }
            val resolver = reactContext.contentResolver
            val itemUri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
            if (itemUri != null) {
                resolver.openOutputStream(itemUri)?.use { it.write(bytes) }
                values.clear()
                values.put(MediaStore.Downloads.IS_PENDING, 0)
                resolver.update(itemUri, values, null, null)
                savedUri = itemUri.toString()
            }
        } else {
            @Suppress("DEPRECATION")
            val dlDir = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
            dlDir.mkdirs()
            val outFile = File(dlDir, fileName)
            FileOutputStream(outFile).use { it.write(bytes) }
            savedUri = "file://${outFile.absolutePath}"
        }

        val res = Arguments.createMap()
        res.putString("fileName", fileName)
        res.putString("uri", savedUri)
        res.putInt("vertexCount", count)
        res.putInt("triangleCount", objTris.size)
        return res
    }

    private fun runReconstructDense3DMM(
        imageUri: String?,
        landmarks: ReadableArray,
        fullHead: Boolean,
        depthScale: Double,
    ): com.facebook.react.bridge.WritableMap {
        val fallbackFile = File(reactContext.cacheDir, "last_face_3d.jpg")
        val targetUri = when {
            !imageUri.isNullOrBlank() && (
                imageUri.startsWith("content://") ||
                    File(imageUri.removePrefix("file://")).exists()
                ) -> imageUri
            fallbackFile.exists() -> "file://${fallbackFile.absolutePath}"
            else -> throw IllegalStateException("No face image available for 3DMM reconstruction")
        }

        val bitmap = decodeUpright(targetUri, 1280)
        try {
            val count = landmarks.size() / 3
            var minX = Float.POSITIVE_INFINITY
            var maxX = Float.NEGATIVE_INFINITY
            var minY = Float.POSITIVE_INFINITY
            var maxY = Float.NEGATIVE_INFINITY

            if (count >= 468) {
                for (i in 0 until count) {
                    val x = landmarks.getDouble(i * 3).toFloat() * bitmap.width
                    val y = landmarks.getDouble(i * 3 + 1).toFloat() * bitmap.height
                    if (x < minX) minX = x; if (x > maxX) maxX = x
                    if (y < minY) minY = y; if (y > maxY) maxY = y
                }
            } else {
                // Fallback centered face box
                minX = bitmap.width * 0.2f; maxX = bitmap.width * 0.8f
                minY = bitmap.height * 0.2f; maxY = bitmap.height * 0.8f
            }

            val faceBox = floatArrayOf(minX, minY, maxX, maxY)
            // BFM v3 already encodes true metric facial depth; do not apply MediaPipe's Z-boost scalar
            val mesh = tddfaEngine.reconstruct(
                bitmap = bitmap,
                faceBox = faceBox,
                fullHead = fullHead,
                depthScale = 1.0f,
            )

            val res = Arguments.createMap()
            res.putString("meshId", mesh.id)
            res.putInt("vertexCount", mesh.vertexCount)
            res.putInt("triangleCount", mesh.triangleCount)
            res.putBoolean("hasTexture", mesh.texture != null)
            res.putBoolean("fullHead", mesh.fullHead)
            res.putString("engine", mesh.engineName)
            res.putInt("inferenceMs", mesh.inferenceMs)
            return res
        } finally {
            bitmap.recycle()
        }
    }
}
