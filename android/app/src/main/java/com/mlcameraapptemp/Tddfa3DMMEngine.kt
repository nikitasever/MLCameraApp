package com.mlcameraapptemp

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import java.io.BufferedInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * On-device 3DDFA-V2 (cleardusk/3DDFA_V2, MIT) Neural 3D Morphable Model engine:
 * - Runs MobileNetV1 (`mb1_120x120.onnx`) via ONNX Runtime with 2-pass tight landmark ROI refinement
 * - Reconstructs all 38,365 real 3DMM BFM v3 facial vertices & 76,073 outward CCW triangles
 * - Stitches a watertight, single-sheet anatomical cranium + sculpted ears + continuous neck
 *   directly onto the exact 579-vertex BFM outer perimeter + caps the 78-vertex mouth opening
 *   (~41,000 vertices / ~82,000 triangles watertight head, or ~164k vertices with 1x Loop Subdivision)
 * - Bakes a seamless 1024x1024 HD Photo UV Texture Atlas (razor-sharp camera face + smooth hair/neck)
 */
class Tddfa3DMMEngine(private val context: Context) {

    private class BfmModelData(
        val numVerts: Int,
        val numTris: Int,
        val shapeDim: Int,
        val expDim: Int,
        val paramMean: FloatArray,
        val paramStd: FloatArray,
        val u: FloatArray,
        val wShpScales: FloatArray,
        val wShpQ: ShortArray,
        val wExpScales: FloatArray,
        val wExpQ: ShortArray,
        val tris: IntArray,      // flat [a, b, c, ...], outward CCW
        val outerLoop: IntArray, // 579 ordered perimeter vertices (CCW from front, index 0 = top forehead)
        val mouthLoop: IntArray, // 78 ordered mouth opening vertices
        val keypoints: IntArray, // 68 BFM landmark vertex indices
    )

    private val env: OrtEnvironment by lazy { OrtEnvironment.getEnvironment() }

    private val session: OrtSession by lazy {
        val modelBytes = context.assets.open("mb1_120x120.onnx").use { it.readBytes() }
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(4)
        }
        env.createSession(modelBytes, opts)
    }

    private val bfm: BfmModelData by lazy { loadBfmAsset() }

    private fun loadBfmAsset(): BfmModelData {
        val raw = BufferedInputStream(context.assets.open("bfm_v3_compact.bin")).use { it.readBytes() }
        val bb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)

        val m0 = bb.get().toInt().toChar()
        val m1 = bb.get().toInt().toChar()
        val m2 = bb.get().toInt().toChar()
        val m3 = bb.get().toInt().toChar()
        require("$m0$m1$m2$m3" == "BFM3") { "Invalid BFM3 asset header" }

        val version = bb.int
        require(version == 1) { "Unsupported BFM3 version: $version" }
        val numVerts = bb.int
        val numTris = bb.int
        val shapeDim = bb.int
        val expDim = bb.int
        val outerLen = bb.int
        val mouthLen = bb.int

        val paramMean = FloatArray(62) { bb.float }
        val paramStd = FloatArray(62) { bb.float }
        val u = FloatArray(numVerts * 3) { bb.float }

        val wShpScales = FloatArray(shapeDim) { bb.float }
        val wShpQ = ShortArray(shapeDim * numVerts * 3)
        bb.asShortBuffer().get(wShpQ)
        bb.position(bb.position() + wShpQ.size * 2)

        val wExpScales = FloatArray(expDim) { bb.float }
        val wExpQ = ShortArray(expDim * numVerts * 3)
        bb.asShortBuffer().get(wExpQ)
        bb.position(bb.position() + wExpQ.size * 2)

        val tris = IntArray(numTris * 3) { bb.short.toInt() and 0xFFFF }
        val outerLoop = IntArray(outerLen) { bb.short.toInt() and 0xFFFF }
        val mouthLoop = IntArray(mouthLen) { bb.short.toInt() and 0xFFFF }
        val keypoints = IntArray(68) { bb.short.toInt() and 0xFFFF }

        return BfmModelData(
            numVerts = numVerts,
            numTris = numTris,
            shapeDim = shapeDim,
            expDim = expDim,
            paramMean = paramMean,
            paramStd = paramStd,
            u = u,
            wShpScales = wShpScales,
            wShpQ = wShpQ,
            wExpScales = wExpScales,
            wExpQ = wExpQ,
            tris = tris,
            outerLoop = outerLoop,
            mouthLoop = mouthLoop,
            keypoints = keypoints,
        )
    }

    /**
     * Run 3DDFA-V2 ONNX neural network and reconstruct a full 3DMM head/face mesh + HD UV photo texture.
     *
     * @param bitmap Upright ARGB_8888 face image
     * @param faceBox [left, top, right, bottom] in image pixel coordinates
     * @param fullHead true = watertight 41k-vertex full head + ears + neck; false = 38.3k-vertex BFM face
     * @param depthScale optional 3-angle profile depth scale (1.0 = default)
     */
    fun reconstruct(
        bitmap: Bitmap,
        faceBox: FloatArray,
        fullHead: Boolean,
        depthScale: Float = 1.0f,
    ): DenseHead3DStore.DenseMesh {
        val t0 = System.nanoTime()
        val data = bfm

        // Pass 1: coarse ROI from face bounding box
        val roi1 = parseRoiBoxFromBbox(faceBox)
        var bestRoi = roi1
        var bestParam = runRegressor(bitmap, roi1)

        // Pass 2: refine ROI tightly around reconstructed 68 3DMM landmarks (as in 3DDFA-V2 video mode)
        try {
            val pts68 = reconstructKeypoints2D(data, bestParam, roi1)
            val roi2 = parseRoiBoxFromLandmarks(pts68)
            val span2 = roi2[2] - roi2[0]
            val maxDim = max(bitmap.width, bitmap.height).toFloat()
            if (span2 >= 36f && span2 <= maxDim * 2.6f && !span2.isNaN()) {
                bestRoi = roi2
                bestParam = runRegressor(bitmap, roi2)
            }
        } catch (_: Throwable) {
            // Keep Pass 1 result if refinement fails
        }

        // Parse 62-dim 3DMM params: 12 pose (3x4) + 40 shape + 10 expression
        val r00 = bestParam[0]; val r01 = bestParam[1]; val r02 = bestParam[2]; val off0 = bestParam[3]
        val r10 = bestParam[4]; val r11 = bestParam[5]; val r12 = bestParam[6]; val off1 = bestParam[7]
        val r20 = bestParam[8]; val r21 = bestParam[9]; val r22 = bestParam[10]; val off2 = bestParam[11]

        // Reconstruct all 38,365 canonical 3DMM vertices: canon = u + w_shp * alpha_shp + w_exp * alpha_exp
        val n3 = data.numVerts * 3
        val canon = data.u.copyOf()
        for (k in 0 until data.shapeDim) {
            val coeff = bestParam[12 + k] * data.wShpScales[k]
            if (abs(coeff) < 1e-12f) continue
            val base = k * n3
            val q = data.wShpQ
            for (j in 0 until n3) {
                canon[j] += q[base + j] * coeff
            }
        }
        for (m in 0 until data.expDim) {
            val coeff = bestParam[12 + data.shapeDim + m] * data.wExpScales[m]
            if (abs(coeff) < 1e-12f) continue
            val base = m * n3
            val q = data.wExpQ
            for (j in 0 until n3) {
                canon[j] += q[base + j] * coeff
            }
        }

        val nv = data.numVerts
        val imgX = FloatArray(nv)
        val imgY = FloatArray(nv)
        val sx = bestRoi[0]; val sy = bestRoi[1]
        val scaleX = (bestRoi[2] - sx) / 120f
        val scaleY = (bestRoi[3] - sy) / 120f

        var minImgX = Float.POSITIVE_INFINITY
        var maxImgX = Float.NEGATIVE_INFINITY
        var minImgY = Float.POSITIVE_INFINITY
        var maxImgY = Float.NEGATIVE_INFINITY

        // Project all 38,365 vertices to upright image pixels via similar_transform(R @ canon + offset)
        for (i in 0 until nv) {
            val cx = canon[i * 3]
            val cy = canon[i * 3 + 1]
            val cz = canon[i * 3 + 2]
            val px = r00 * cx + r01 * cy + r02 * cz + off0
            val py = r10 * cx + r11 * cy + r12 * cz + off1
            val ix = (px - 1f) * scaleX + sx
            val iy = (120f - py) * scaleY + sy
            imgX[i] = ix
            imgY[i] = iy
            if (ix < minImgX) minImgX = ix
            if (ix > maxImgX) maxImgX = ix
            if (iy < minImgY) minImgY = iy
            if (iy > maxImgY) maxImgY = iy
        }

        // Normalize canonical Y-up (+Z forward, +X right) face coordinates around skull center
        // Canonical BFM: X in [-78k, +76k], Y in [-90k, +89k], Z in [+12k, +132k]
        // Keep true BFM metric facial Z (never scale Z by 1.45x like MediaPipe's shallow mesh)
        val clampedDepth = depthScale.coerceIn(0.85f, 1.15f)
        val invScale = 1f / 106000f
        val centerZ = 38000f
        val faceVx = FloatArray(nv)
        val faceVy = FloatArray(nv)
        val faceVz = FloatArray(nv)
        for (i in 0 until nv) {
            faceVx[i] = canon[i * 3] * invScale
            faceVy[i] = canon[i * 3 + 1] * invScale
            faceVz[i] = (canon[i * 3 + 2] - centerZ) * invScale * clampedDepth
        }

        // Compute square photo crop window for 1024x1024 HD UV Texture Atlas
        val imgW = bitmap.width
        val imgH = bitmap.height
        val pixBuf = IntArray(imgW * imgH)
        bitmap.getPixels(pixBuf, 0, imgW, 0, 0, imgW, imgH)

        val faceSpanX = (maxImgX - minImgX).coerceAtLeast(32f)
        val faceSpanY = (maxImgY - minImgY).coerceAtLeast(32f)
        val faceMidX = (minImgX + maxImgX) * 0.5f
        val faceMidY = (minImgY + maxImgY) * 0.5f
        val cropHalf = max(faceSpanX, faceSpanY) * 0.88f
        val cropLeft = faceMidX - cropHalf
        val cropTop = faceMidY - cropHalf
        val cropSize = (cropHalf * 2f).coerceAtLeast(32f)

        // UV mapping: face occupies central radius ~0.27 inside [0..1]x[0..1],
        // leaving smooth 220px polar annulus all around for cranium, hair, ears, and neck
        val faceVu = FloatArray(nv)
        val faceVv = FloatArray(nv)
        val faceVr = FloatArray(nv)
        val faceVg = FloatArray(nv)
        val faceVb = FloatArray(nv)

        for (i in 0 until nv) {
            val px = imgX[i]
            val py = imgY[i]
            faceVu[i] = ((px - cropLeft) / cropSize).coerceIn(0.18f, 0.82f)
            faceVv[i] = ((py - cropTop) / cropSize).coerceIn(0.18f, 0.82f)
            sampleBilinearRgb(pixBuf, imgW, imgH, px, py, faceVr, faceVg, faceVb, i)
        }

        // Compute exact UV center of outerLoop for distortion-free radial UV continuity
        var minU = 1f; var maxU = 0f; var minV = 1f; var maxV = 0f
        for (vi in data.outerLoop) {
            if (faceVu[vi] < minU) minU = faceVu[vi]
            if (faceVu[vi] > maxU) maxU = faceVu[vi]
            if (faceVv[vi] < minV) minV = faceVv[vi]
            if (faceVv[vi] > maxV) maxV = faceVv[vi]
        }
        val uvCenterU = (minU + maxU) * 0.5f
        val uvCenterV = (minV + maxV) * 0.5f

        // Sample authentic lit mid-face skin tone (forehead + upper cheekbones + nose bridge — avoids shadowed jaw/beard)
        val topIdx = data.outerLoop[0]
        val chinIdx = data.outerLoop[data.outerLoop.size / 2]
        val noseBridgeIdx = data.keypoints[27]
        val leftEyeInnerIdx = data.keypoints[39]
        val rightEyeInnerIdx = data.keypoints[42]
        val leftJawIdx = data.keypoints[2]
        val rightJawIdx = data.keypoints[14]

        val fhX = lerp(imgX[noseBridgeIdx], imgX[topIdx], 0.55f)
        val fhY = lerp(imgY[noseBridgeIdx], imgY[topIdx], 0.55f)
        val lcX = lerp(imgX[leftEyeInnerIdx], imgX[leftJawIdx], 0.48f)
        val lcY = lerp(imgY[leftEyeInnerIdx], imgY[leftJawIdx], 0.48f)
        val rcX = lerp(imgX[rightEyeInnerIdx], imgX[rightJawIdx], 0.48f)
        val rcY = lerp(imgY[rightEyeInnerIdx], imgY[rightJawIdx], 0.48f)

        val fhRgb = samplePatchRgb(pixBuf, imgW, imgH, fhX, fhY, radius = 4)
        val lcRgb = samplePatchRgb(pixBuf, imgW, imgH, lcX, lcY, radius = 4)
        val rcRgb = samplePatchRgb(pixBuf, imgW, imgH, rcX, rcY, radius = 4)

        val skinR = (fhRgb[0] + lcRgb[0] + rcRgb[0] + faceVr[noseBridgeIdx]) * 0.25f
        val skinG = (fhRgb[1] + lcRgb[1] + rcRgb[1] + faceVg[noseBridgeIdx]) * 0.25f
        val skinB = (fhRgb[2] + lcRgb[2] + rcRgb[2] + faceVb[noseBridgeIdx]) * 0.25f

        // Sample eyebrow reference tone (always on-face, never background wall)
        val browIndices = intArrayOf(18, 19, 20, 23, 24, 25)
        var browR = 0f; var browG = 0f; var browB = 0f
        for (bi in browIndices) {
            val vi = data.keypoints[bi]
            browR += faceVr[vi]; browG += faceVg[vi]; browB += faceVb[vi]
        }
        browR /= browIndices.size; browG /= browIndices.size; browB /= browIndices.size

        val hairRgb = estimateHairRgb(
            pixBuf = pixBuf,
            w = imgW,
            h = imgH,
            topX = imgX[topIdx],
            topY = imgY[topIdx],
            chinX = imgX[chinIdx],
            chinY = imgY[chinIdx],
            faceWidthPx = faceSpanX,
            skinR = skinR,
            skinG = skinG,
            skinB = skinB,
            browR = browR,
            browG = browG,
            browB = browB,
        )

        // Clean neck skin tone derived directly from lit skin (immune to beard/collar/shirt pollution)
        val neckR = (skinR * 0.92f).coerceIn(0f, 1f)
        val neckG = (skinG * 0.90f).coerceIn(0f, 1f)
        val neckB = (skinB * 0.89f).coerceIn(0f, 1f)

        // Bake 1024x1024 seamless HD UV texture atlas using exact boundary color continuity
        val texBitmap = bakeSeamlessTexture(
            source = bitmap,
            cropLeft = cropLeft,
            cropTop = cropTop,
            cropSize = cropSize,
            uvCenterU = uvCenterU,
            uvCenterV = uvCenterV,
            outerLoop = data.outerLoop,
            faceVu = faceVu,
            faceVv = faceVv,
            faceVr = faceVr,
            faceVg = faceVg,
            faceVb = faceVb,
            skinRgb = floatArrayOf(skinR, skinG, skinB),
            hairRgb = hairRgb,
            neckRgb = floatArrayOf(neckR, neckG, neckB),
        )

        val built = if (fullHead) {
            stitchWatertightFullHead(
                data = data,
                faceVx = faceVx,
                faceVy = faceVy,
                faceVz = faceVz,
                faceVu = faceVu,
                faceVv = faceVv,
                faceVr = faceVr,
                faceVg = faceVg,
                faceVb = faceVb,
                uvCenterU = uvCenterU,
                uvCenterV = uvCenterV,
                skinRgb = floatArrayOf(skinR, skinG, skinB),
                hairRgb = hairRgb,
                neckRgb = floatArrayOf(neckR, neckG, neckB),
                texBitmap = texBitmap,
                inferenceMs = ((System.nanoTime() - t0) / 1_000_000L).toInt(),
            )
        } else {
            val isFace = BooleanArray(nv) { true }
            val faceTris = data.tris.copyOf()
            val (vnx, vny, vnz) = GlbObjExporter.computeSmoothNormals(faceVx, faceVy, faceVz, faceTris)
            DenseHead3DStore.DenseMesh(
                id = DenseHead3DStore.nextId(),
                vx = faceVx,
                vy = faceVy,
                vz = faceVz,
                vu = faceVu,
                vv = faceVv,
                vr = faceVr,
                vg = faceVg,
                vb = faceVb,
                vnx = vnx,
                vny = vny,
                vnz = vnz,
                isFaceVertex = isFace,
                triangles = faceTris,
                faceVertexCount = nv,
                fullHead = false,
                texture = texBitmap,
                previewTriangles = faceTris,
                engineName = "3DDFA-V2 BFM",
                inferenceMs = ((System.nanoTime() - t0) / 1_000_000L).toInt(),
            )
        }

        return DenseHead3DStore.put(built)
    }

    /** Run MobileNetV1 ONNX session on 120x120 BGR NCHW crop and de-normalize 62 params. */
    private fun runRegressor(bitmap: Bitmap, roiBox: FloatArray): FloatArray {
        val sx = roiBox[0]; val sy = roiBox[1]
        val ex = roiBox[2]; val ey = roiBox[3]
        val dw = (ex - sx).coerceAtLeast(1f)
        val dh = (ey - sy).coerceAtLeast(1f)

        val imgW = bitmap.width
        val imgH = bitmap.height
        val input = FloatArray(3 * 120 * 120)
        val plane = 120 * 120

        // Sample 120x120 crop with bilinear interpolation & zero padding (exact OpenCV crop_img + resize)
        for (y in 0 until 120) {
            val fy = sy + (y + 0.5f) * dh / 120f - 0.5f
            val y0 = floor(fy).toInt()
            val y1 = y0 + 1
            val wy1 = fy - y0
            val wy0 = 1f - wy1
            val rowOff = y * 120

            for (x in 0 until 120) {
                val fx = sx + (x + 0.5f) * dw / 120f - 0.5f
                val x0 = floor(fx).toInt()
                val x1 = x0 + 1
                val wx1 = fx - x0
                val wx0 = 1f - wx1

                var b = 0f; var g = 0f; var r = 0f
                if (x0 in 0 until imgW && y0 in 0 until imgH) {
                    val p = bitmap.getPixel(x0, y0)
                    val w = wx0 * wy0
                    b += Color.blue(p) * w; g += Color.green(p) * w; r += Color.red(p) * w
                }
                if (x1 in 0 until imgW && y0 in 0 until imgH) {
                    val p = bitmap.getPixel(x1, y0)
                    val w = wx1 * wy0
                    b += Color.blue(p) * w; g += Color.green(p) * w; r += Color.red(p) * w
                }
                if (x0 in 0 until imgW && y1 in 0 until imgH) {
                    val p = bitmap.getPixel(x0, y1)
                    val w = wx0 * wy1
                    b += Color.blue(p) * w; g += Color.green(p) * w; r += Color.red(p) * w
                }
                if (x1 in 0 until imgW && y1 in 0 until imgH) {
                    val p = bitmap.getPixel(x1, y1)
                    val w = wx1 * wy1
                    b += Color.blue(p) * w; g += Color.green(p) * w; r += Color.red(p) * w
                }

                val idx = rowOff + x
                // BGR order, normalized (v - 127.5) / 128.0
                input[idx] = (b - 127.5f) / 128f
                input[plane + idx] = (g - 127.5f) / 128f
                input[2 * plane + idx] = (r - 127.5f) / 128f
            }
        }

        val inputName = session.inputNames.iterator().next()
        val rawOut = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(input),
            longArrayOf(1L, 3L, 120L, 120L),
        ).use { tensor ->
            session.run(mapOf(inputName to tensor)).use { results ->
                @Suppress("UNCHECKED_CAST")
                val arr = results[0].value as Array<FloatArray>
                arr[0].copyOf()
            }
        }

        val data = bfm
        return FloatArray(62) { i -> rawOut[i] * data.paramStd[i] + data.paramMean[i] }
    }

    private fun reconstructKeypoints2D(
        data: BfmModelData,
        param: FloatArray,
        roiBox: FloatArray,
    ): FloatArray {
        val r00 = param[0]; val r01 = param[1]; val r02 = param[2]; val off0 = param[3]
        val r10 = param[4]; val r11 = param[5]; val r12 = param[6]; val off1 = param[7]
        val sx = roiBox[0]; val sy = roiBox[1]
        val scaleX = (roiBox[2] - sx) / 120f
        val scaleY = (roiBox[3] - sy) / 120f
        val n3 = data.numVerts * 3
        val out = FloatArray(68 * 2)

        for (i in 0 until 68) {
            val vi = data.keypoints[i]
            val j0 = vi * 3
            var cx = data.u[j0]
            var cy = data.u[j0 + 1]
            var cz = data.u[j0 + 2]
            for (k in 0 until data.shapeDim) {
                val c = param[12 + k] * data.wShpScales[k]
                val b = k * n3 + j0
                cx += data.wShpQ[b] * c
                cy += data.wShpQ[b + 1] * c
                cz += data.wShpQ[b + 2] * c
            }
            for (m in 0 until data.expDim) {
                val c = param[12 + data.shapeDim + m] * data.wExpScales[m]
                val b = m * n3 + j0
                cx += data.wExpQ[b] * c
                cy += data.wExpQ[b + 1] * c
                cz += data.wExpQ[b + 2] * c
            }
            val px = r00 * cx + r01 * cy + r02 * cz + off0
            val py = r10 * cx + r11 * cy + r12 * cz + off1
            out[i * 2] = (px - 1f) * scaleX + sx
            out[i * 2 + 1] = (120f - py) * scaleY + sy
        }
        return out
    }

    private fun parseRoiBoxFromBbox(bbox: FloatArray): FloatArray {
        val left = bbox[0]; val top = bbox[1]; val right = bbox[2]; val bottom = bbox[3]
        val oldSize = ((right - left) + (bottom - top)) * 0.5f
        val cx = (left + right) * 0.5f
        val cy = (top + bottom) * 0.5f + oldSize * 0.14f
        val size = (oldSize * 1.58f).roundToInt().toFloat().coerceAtLeast(32f)
        return floatArrayOf(cx - size * 0.5f, cy - size * 0.5f, cx + size * 0.5f, cy + size * 0.5f)
    }

    private fun parseRoiBoxFromLandmarks(pts68: FloatArray): FloatArray {
        var minX = Float.POSITIVE_INFINITY; var maxX = Float.NEGATIVE_INFINITY
        var minY = Float.POSITIVE_INFINITY; var maxY = Float.NEGATIVE_INFINITY
        for (i in 0 until 68) {
            val x = pts68[i * 2]; val y = pts68[i * 2 + 1]
            if (x < minX) minX = x; if (x > maxX) maxX = x
            if (y < minY) minY = y; if (y > maxY) maxY = y
        }
        val cx = (minX + maxX) * 0.5f
        val cy = (minY + maxY) * 0.5f
        val radius = max(maxX - minX, maxY - minY) * 0.5f
        val llength = sqrt((radius * 2f) * (radius * 2f) * 2f)
        return floatArrayOf(
            cx - llength * 0.5f,
            cy - llength * 0.5f,
            cx + llength * 0.5f,
            cy + llength * 0.5f,
        )
    }

    /**
     * Close-hairline + eyebrow-anchored hair tone detector:
     * Probes right above the forehead hairline (0.08..0.22 faceH) where real hair sits,
     * rejects bare forehead skin and neutral beige/grey room walls, and anchors against eyebrow tone.
     */
    private fun estimateHairRgb(
        pixBuf: IntArray,
        w: Int,
        h: Int,
        topX: Float,
        topY: Float,
        chinX: Float,
        chinY: Float,
        faceWidthPx: Float,
        skinR: Float,
        skinG: Float,
        skinB: Float,
        browR: Float,
        browG: Float,
        browB: Float,
    ): FloatArray {
        val upX = topX - chinX
        val upY = topY - chinY
        val candidates = ArrayList<FloatArray>(12)
        val fracUp = floatArrayOf(0.08f, 0.14f, 0.22f)
        val offsetLat = floatArrayOf(-0.28f, -0.14f, 0f, 0.14f, 0.28f)
        val skinLum = 0.299f * skinR + 0.587f * skinG + 0.114f * skinB

        for (fu in fracUp) {
            for (lat in offsetLat) {
                val sx = topX + upX * fu + lat * faceWidthPx
                val sy = topY + upY * fu
                if (sx < 4f || sx > w - 5f || sy < 4f || sy > h - 5f) continue
                val rgb = samplePatchRgb(pixBuf, w, h, sx, sy, radius = 4)
                val r = rgb[0]; val g = rgb[1]; val b = rgb[2]
                val lum = 0.299f * r + 0.587f * g + 0.114f * b
                val maxC = max(r, max(g, b))
                val minC = min(r, min(g, b))
                val sat = maxC - minC
                val skinDist = sqrt((r - skinR) * (r - skinR) + (g - skinG) * (g - skinG) + (b - skinB) * (b - skinB))
                // Reject bright/beige/grey background walls and bare forehead skin
                if (lum > 0.52f && sat < 0.15f) continue
                if (lum > skinLum * 0.96f) continue
                if (skinDist < 0.11f && lum > 0.30f) continue
                candidates.add(rgb)
            }
        }

        // Eyebrow fallback is guaranteed on-face and never hits room walls
        val browFallback = floatArrayOf(
            (browR * 0.68f).coerceIn(0.07f, 0.36f),
            (browG * 0.65f).coerceIn(0.05f, 0.30f),
            (browB * 0.62f).coerceIn(0.04f, 0.26f),
        )

        if (candidates.isEmpty()) {
            return browFallback
        }

        candidates.sortBy { 0.299f * it[0] + 0.587f * it[1] + 0.114f * it[2] }
        val take = max(1, (candidates.size + 2) / 3)
        var sr = 0f; var sg = 0f; var sb = 0f
        for (i in 0 until take) {
            sr += candidates[i][0]
            sg += candidates[i][1]
            sb += candidates[i][2]
        }
        val hr = sr / take; val hg = sg / take; val hb = sb / take
        // Blend 75% sampled hairline + 25% eyebrow anchor for natural tone stability
        return floatArrayOf(
            lerp(hr, browFallback[0], 0.25f),
            lerp(hg, browFallback[1], 0.25f),
            lerp(hb, browFallback[2], 0.25f),
        )
    }

    /**
     * Bake a 1024x1024 seamless HD UV Texture Atlas:
     * - Builds a 360-bin polar boundary color & radius table directly from the BFM outerLoop pixels
     *   so the jawline/beard/temples/forehead continue across the seam with ZERO visible step line.
     * - Blends smoothly outward into sculpted hair strands (cranium/crown/occiput), warm ear skin,
     *   and shaded neck skin.
     */
    private fun bakeSeamlessTexture(
        source: Bitmap,
        cropLeft: Float,
        cropTop: Float,
        cropSize: Float,
        uvCenterU: Float,
        uvCenterV: Float,
        outerLoop: IntArray,
        faceVu: FloatArray,
        faceVv: FloatArray,
        faceVr: FloatArray,
        faceVg: FloatArray,
        faceVb: FloatArray,
        skinRgb: FloatArray,
        hairRgb: FloatArray,
        neckRgb: FloatArray,
    ): Bitmap {
        val sz = 1024
        val tex = Bitmap.createBitmap(sz, sz, Bitmap.Config.ARGB_8888)
        val pixels = IntArray(sz * sz)

        val hr = hairRgb[0]; val hg = hairRgb[1]; val hb = hairRgb[2]
        val skinR = skinRgb[0]; val skinG = skinRgb[1]; val skinB = skinRgb[2]
        val skinLum = 0.299f * skinR + 0.587f * skinG + 0.114f * skinB
        val nr = neckRgb[0]; val ng = neckRgb[1]; val nb = neckRgb[2]
        val twoPi = (2.0 * PI).toFloat()

        // 1. Build 360-bin polar table of exact outerLoop UV radius & clean (wall-filtered!) boundary RGB
        val bins = 360
        val binR = FloatArray(bins)
        val binCr = FloatArray(bins)
        val binCg = FloatArray(bins)
        val binCb = FloatArray(bins)
        val binCnt = IntArray(bins)

        for (vi in outerLoop) {
            val du = faceVu[vi] - uvCenterU
            val dv = faceVv[vi] - uvCenterV
            val d = sqrt(du * du + dv * dv)
            var ang = atan2(dv, du) // [-pi, pi]
            if (ang < 0f) ang += twoPi
            val b = ((ang / twoPi) * bins).toInt().coerceIn(0, bins - 1)
            binR[b] += d

            val vr = faceVr[vi]; val vg = faceVg[vi]; val vb = faceVb[vi]
            val lum = 0.299f * vr + 0.587f * vg + 0.114f * vb
            val sat = max(vr, max(vg, vb)) - min(vr, min(vg, vb))
            // Reject bright neutral wall pixels on grazing temple edges
            val isWall = (lum > skinLum * 1.12f && sat < 0.16f) || (lum > 0.74f && sat < 0.18f)
            if (isWall) {
                val upCos = -sin(atan2(dv, du))
                val fbW = smoothstep(0.05f, 0.55f, upCos)
                binCr[b] += lerp(skinR, hr, fbW * 0.5f)
                binCg[b] += lerp(skinG, hg, fbW * 0.5f)
                binCb[b] += lerp(skinB, hb, fbW * 0.5f)
            } else {
                binCr[b] += vr; binCg[b] += vg; binCb[b] += vb
            }
            binCnt[b]++
        }
        val seamDist = FloatArray(bins)
        val seamCr = FloatArray(bins)
        val seamCg = FloatArray(bins)
        val seamCb = FloatArray(bins)
        for (b in 0 until bins) {
            if (binCnt[b] > 0) {
                seamDist[b] = binR[b] / binCnt[b]
                seamCr[b] = binCr[b] / binCnt[b]
                seamCg[b] = binCg[b] / binCnt[b]
                seamCb[b] = binCb[b] / binCnt[b]
            } else {
                var off = 1
                while (off < bins) {
                    val b1 = (b + off) % bins
                    val b2 = (b - off + bins) % bins
                    if (binCnt[b1] > 0) {
                        seamDist[b] = binR[b1] / binCnt[b1]
                        seamCr[b] = binCr[b1] / binCnt[b1]
                        seamCg[b] = binCg[b1] / binCnt[b1]
                        seamCb[b] = binCb[b1] / binCnt[b1]
                        break
                    }
                    if (binCnt[b2] > 0) {
                        seamDist[b] = binR[b2] / binCnt[b2]
                        seamCr[b] = binCr[b2] / binCnt[b2]
                        seamCg[b] = binCg[b2] / binCnt[b2]
                        seamCb[b] = binCb[b2] / binCnt[b2]
                        break
                    }
                    off++
                }
            }
        }
        // Circular box smooth (+-10 bins) for ultra-smooth angular continuity
        val smDist = FloatArray(bins)
        val smR = FloatArray(bins)
        val smG = FloatArray(bins)
        val smB = FloatArray(bins)
        for (b in 0 until bins) {
            var sd = 0f; var sr = 0f; var sg = 0f; var sb = 0f
            for (k in -10..10) {
                val idx = (b + k + bins) % bins
                sd += seamDist[idx]; sr += seamCr[idx]; sg += seamCg[idx]; sb += seamCb[idx]
            }
            val inv21 = 1f / 21f
            smDist[b] = sd * inv21; smR[b] = sr * inv21; smG[b] = sg * inv21; smB[b] = sb * inv21
        }

        // 2. Render cropped high-res camera photo into a temporary 1024x1024 buffer for per-pixel soft compositing
        val photoBmp = Bitmap.createBitmap(sz, sz, Bitmap.Config.ARGB_8888)
        val photoCanvas = Canvas(photoBmp)
        val drawMat = Matrix().apply {
            postTranslate(-cropLeft, -cropTop)
            val s = (sz - 1).toFloat() / cropSize
            postScale(s, s)
        }
        photoCanvas.drawBitmap(source, drawMat, Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG))
        val photoPixels = IntArray(sz * sz)
        photoBmp.getPixels(photoPixels, 0, sz, 0, 0, sz, sz)
        photoBmp.recycle()

        // 3. Per-pixel seamless composite:
        //    - Center face (dist < 0.85 * sDist): 100% razor-sharp camera photo
        //    - Grazing outer silhouette (0.72..0.98 * sDist): soft feather + automatic white-wall rejection at temples!
        //    - Cranium/ears/neck (dist >= sDist): natural hair tapering cleanly before nape, 100% uniform neck skin
        for (py in 0 until sz) {
            val v = py.toFloat() / (sz - 1)
            val dv = v - uvCenterV
            val rowOff = py * sz
            for (px in 0 until sz) {
                val u = px.toFloat() / (sz - 1)
                val du = u - uvCenterU
                val dist = sqrt(du * du + dv * dv)
                val ang = atan2(dv, du) // -pi/2 = top forehead, +pi/2 = bottom chin
                val angPos = if (ang < 0f) ang + twoPi else ang
                val bf = (angPos / twoPi) * bins
                val b0 = bf.toInt() % bins
                val b1 = (b0 + 1) % bins
                val frac = bf - floor(bf)

                val sDist = lerp(smDist[b0], smDist[b1], frac)
                val bCr = lerp(smR[b0], smR[b1], frac)
                val bCg = lerp(smG[b0], smG[b1], frac)
                val bCb = lerp(smB[b0], smB[b1], frac)

                val t = ((dist - sDist) / (0.482f - sDist).coerceAtLeast(0.05f)).coerceIn(0f, 1f)
                val upCos = -sin(ang) // +1 forehead, 0 ears, -1 chin

                // Soft, organic cranial hair coverage that finishes cleanly at the nape (t = 0.66) BEFORE the neck!
                val hairAngleW = smoothstep(-0.22f, 0.42f, upCos)
                val topFactor = smoothstep(0.05f, 0.55f, upCos)
                val earSkinReserve = smoothstep(0.16f, 0.30f, t) // keeps warm skin around temples & ears
                val hairFadeIn = smoothstep(0.00f, 0.12f, t) * (topFactor + (1f - topFactor) * earSkinReserve)
                val hairFadeOut = 1f - smoothstep(0.46f, 0.66f, t)
                val hairW = (hairAngleW * hairFadeIn * hairFadeOut).coerceIn(0f, 1f)

                // Uniform smooth neck skin below chin AND all the way around lower neck (t >= 0.65)
                val neckW = max(
                    (1f - hairAngleW) * smoothstep(0.08f, 0.48f, t),
                    smoothstep(0.56f, 0.72f, t),
                ).coerceIn(0f, 1f)

                val edgeSkinW = smoothstep(0.02f, 0.34f, t)
                val localSkinR = lerp(bCr, lerp(skinR, nr, neckW), edgeSkinW)
                val localSkinG = lerp(bCg, lerp(skinG, ng, neckW), edgeSkinW)
                val localSkinB = lerp(bCb, lerp(skinB, nb, neckW), edgeSkinW)

                var bgR = lerp(localSkinR, hr, hairW)
                var bgG = lerp(localSkinG, hg, hairW)
                var bgB = lerp(localSkinB, hb, hairW)

                if (hairW > 0.08f) {
                    // Subtle organic hair shading (zero harsh stripes)
                    val grain = sin(ang * 42f + t * 12f) * 0.014f + sin(ang * 97f - t * 9f) * 0.008f
                    val crownAO = 1f - sin(t * PI.toFloat()).coerceAtLeast(0f) * 0.10f + grain * hairW
                    bgR *= crownAO; bgG *= crownAO; bgB *= crownAO
                } else if (neckW > 0.15f && upCos < 0f) {
                    val jawShadow = 1f - 0.10f * exp(-((t - 0.22f) * 4.0f).let { it * it }) * (-upCos)
                    bgR *= jawShadow; bgG *= jawShadow; bgB *= jawShadow
                }

                // Soft radial alpha for camera photo inside face oval
                val rNorm = dist / sDist.coerceAtLeast(0.02f)
                var outR = bgR; var outG = bgG; var outB = bgB
                if (rNorm < 1.00f) {
                    val pp = photoPixels[rowOff + px]
                    val pr = Color.red(pp) / 255f
                    val pg = Color.green(pp) / 255f
                    val pb = Color.blue(pp) / 255f

                    // Tighten silhouette slightly on upper temples where BFM mask can overshoot onto room wall
                    val templeTight = 0.90f + 0.08f * (1f - smoothstep(0.05f, 0.75f, upCos))
                    var photoAlpha = 1f - smoothstep(templeTight - 0.10f, templeTight, rNorm)

                    // Suppress bright neutral room-wall pixels anywhere near the outer rim (rNorm > 0.68)
                    if (rNorm > 0.68f && photoAlpha > 0f) {
                        val pLum = 0.299f * pr + 0.587f * pg + 0.114f * pb
                        val pSat = max(pr, max(pg, pb)) - min(pr, min(pg, pb))
                        val rimW = smoothstep(0.68f, 0.84f, rNorm)
                        val wallScore = smoothstep(skinLum * 1.08f, skinLum * 1.24f, pLum) *
                            (1f - smoothstep(0.08f, 0.19f, pSat))
                        photoAlpha *= (1f - wallScore * rimW)
                    }

                    outR = lerp(bgR, pr, photoAlpha)
                    outG = lerp(bgG, pg, photoAlpha)
                    outB = lerp(bgB, pb, photoAlpha)
                }

                pixels[rowOff + px] = Color.rgb(
                    (outR * 255f).roundToInt().coerceIn(0, 255),
                    (outG * 255f).roundToInt().coerceIn(0, 255),
                    (outB * 255f).roundToInt().coerceIn(0, 255),
                )
            }
        }
        tex.setPixels(pixels, 0, sz, 0, 0, sz, sz)
        return tex
    }

    private fun catmull(p0: Float, p1: Float, p2: Float, p3: Float, u: Float): Float {
        val u2 = u * u
        val u3 = u2 * u
        return 0.5f * (
            2f * p1 +
                (-p0 + p2) * u +
                (2f * p0 - 5f * p1 + 4f * p2 - p3) * u2 +
                (-p0 + 3f * p1 - 3f * p2 + p3) * u3
            )
    }

    /**
     * Seamlessly stitch a watertight single-sheet anatomical cranium + sculpted ears + continuous neck
     * directly onto the 579-vertex BFM outer perimeter (`outerLoop`) + cap the 78-vertex `mouthLoop`.
     * Uses C1-smooth 4-segment Catmull-Rom sweeps through anatomical crown, mastoid, occiput,
     * submental jawline hollow, and cylindrical neck.
     */
    private fun stitchWatertightFullHead(
        data: BfmModelData,
        faceVx: FloatArray,
        faceVy: FloatArray,
        faceVz: FloatArray,
        faceVu: FloatArray,
        faceVv: FloatArray,
        faceVr: FloatArray,
        faceVg: FloatArray,
        faceVb: FloatArray,
        uvCenterU: Float,
        uvCenterV: Float,
        skinRgb: FloatArray,
        hairRgb: FloatArray,
        neckRgb: FloatArray,
        texBitmap: Bitmap,
        inferenceMs: Int,
    ): DenseHead3DStore.DenseMesh {
        val nv = data.numVerts
        val outer = data.outerLoop
        val mouth = data.mouthLoop
        val oLen = outer.size // 579
        val mLen = mouth.size // 78

        // Measure face bounding box in canonical Y-up space for exact anatomical proportions
        var topY = Float.NEGATIVE_INFINITY
        var botY = Float.POSITIVE_INFINITY
        var maxAbsX = 0.001f
        for (vi in outer) {
            if (faceVy[vi] > topY) topY = faceVy[vi]
            if (faceVy[vi] < botY) botY = faceVy[vi]
            val ax = abs(faceVx[vi])
            if (ax > maxAbsX) maxAbsX = ax
        }
        val faceHalfH = ((topY - botY) * 0.5f).coerceAtLeast(0.5f)
        val headW = maxAbsX.coerceAtLeast(0.55f)

        // Ring topology: 22 rings x 145 vertices for smooth rounded skull dome & neck
        val ringM = 145
        val numRings = 22
        val mouthCenterIdx = nv
        val ringBaseIdx = nv + 1
        val poleIdx = ringBaseIdx + numRings * ringM
        val totalVerts = poleIdx + 1

        val vx = FloatArray(totalVerts)
        val vy = FloatArray(totalVerts)
        val vz = FloatArray(totalVerts)
        val vu = FloatArray(totalVerts)
        val vv = FloatArray(totalVerts)
        val vr = FloatArray(totalVerts)
        val vg = FloatArray(totalVerts)
        val vb = FloatArray(totalVerts)
        val isFace = BooleanArray(totalVerts)

        System.arraycopy(faceVx, 0, vx, 0, nv)
        System.arraycopy(faceVy, 0, vy, 0, nv)
        System.arraycopy(faceVz, 0, vz, 0, nv)
        System.arraycopy(faceVu, 0, vu, 0, nv)
        System.arraycopy(faceVv, 0, vv, 0, nv)
        System.arraycopy(faceVr, 0, vr, 0, nv)
        System.arraycopy(faceVg, 0, vg, 0, nv)
        System.arraycopy(faceVb, 0, vb, 0, nv)
        for (i in 0 until nv) isFace[i] = true

        // 1. Mouth interior recessed cap vertex (UV anchored cleanly at lip center — zero stretched triangles!)
        var mx = 0f; var my = 0f; var mz = 0f; var mu = 0f; var mv = 0f
        for (vi in mouth) {
            mx += faceVx[vi]; my += faceVy[vi]; mz += faceVz[vi]
            mu += faceVu[vi]; mv += faceVv[vi]
        }
        vx[mouthCenterIdx] = mx / mLen
        vy[mouthCenterIdx] = my / mLen
        vz[mouthCenterIdx] = mz / mLen - 0.08f
        vu[mouthCenterIdx] = mu / mLen
        vv[mouthCenterIdx] = mv / mLen
        vr[mouthCenterIdx] = 0.24f; vg[mouthCenterIdx] = 0.12f; vb[mouthCenterIdx] = 0.14f

        // Anchor columns from 579-vertex outerLoop
        val segStart = IntArray(ringM) { j -> (j * oLen) / ringM }
        val anchorX = FloatArray(ringM)
        val anchorY = FloatArray(ringM)
        val anchorZ = FloatArray(ringM)
        val anchorR = FloatArray(ringM)
        val anchorG = FloatArray(ringM)
        val anchorB = FloatArray(ringM)
        val anchorUvAng = FloatArray(ringM)
        val anchorUvDist = FloatArray(ringM)
        val anchorTheta = FloatArray(ringM)

        for (j in 0 until ringM) {
            val kCenter = segStart[j]
            val vPrev = outer[(kCenter - 1 + oLen) % oLen]
            val vCur = outer[kCenter]
            val vNext = outer[(kCenter + 1) % oLen]
            anchorX[j] = (faceVx[vPrev] + 2f * faceVx[vCur] + faceVx[vNext]) * 0.25f
            anchorY[j] = (faceVy[vPrev] + 2f * faceVy[vCur] + faceVy[vNext]) * 0.25f
            anchorZ[j] = (faceVz[vPrev] + 2f * faceVz[vCur] + faceVz[vNext]) * 0.25f
            anchorR[j] = (faceVr[vPrev] + 2f * faceVr[vCur] + faceVr[vNext]) * 0.25f
            anchorG[j] = (faceVg[vPrev] + 2f * faceVg[vCur] + faceVg[vNext]) * 0.25f
            anchorB[j] = (faceVb[vPrev] + 2f * faceVb[vCur] + faceVb[vNext]) * 0.25f

            val du = faceVu[vCur] - uvCenterU
            val dv = faceVv[vCur] - uvCenterV
            anchorUvAng[j] = atan2(dv, du)
            anchorUvDist[j] = sqrt(du * du + dv * dv)

            anchorTheta[j] = atan2(anchorX[j] / headW, (anchorY[j] - (topY + botY) * 0.5f) / faceHalfH)
        }

        // True spherical/ellipsoidal human cranium & cervical landmarks (zero flat top or boxy corners)
        val skullCenterY = (topY + botY) * 0.5f + faceHalfH * 0.22f
        val skullCenterZ = -headW * 0.44f
        val eRx = headW * 1.00f
        val eRy = faceHalfH * 1.15f    // rounded crown apex above forehead
        val eRz = headW * 1.18f        // rounded posterior occipital sphere
        val neckCenterZ = -headW * 0.46f
        val neckRx = headW * 0.54f
        val neckRz = headW * 0.50f
        val napeY = botY + faceHalfH * 0.02f
        val neckBaseY = botY - faceHalfH * 0.60f

        // 5 Catmull-Rom control knots per column (duplicated at ends for 4 smooth segments)
        val kx = FloatArray(7)
        val ky = FloatArray(7)
        val kz = FloatArray(7)

        val phiCrown = (PI * 0.46).toFloat()
        val sinCrown = sin(phiCrown); val cosCrown = cos(phiCrown)
        val phiOcc = (PI * 0.78).toFloat()
        val sinOcc = sin(phiOcc); val cosOcc = cos(phiOcc)

        for (j in 0 until ringM) {
            val th = anchorTheta[j]
            val ax = anchorX[j]; val ay = anchorY[j]; val az = anchorZ[j]
            val sinTh = sin(th)
            val cosTh = cos(th)
            val upperW = smoothstep(-0.68f, 0.12f, cosTh)
            val uvAng = anchorUvAng[j]
            val uvDist0 = anchorUvDist[j]
            val uvCos = cos(uvAng)
            val uvSin = sin(uvAng)

            // K0: exact BFM outerLoop seam
            kx[0] = ax; ky[0] = ay; kz[0] = az
            kx[1] = ax; ky[1] = ay; kz[1] = az

            // K1: True anatomical ellipsoid crown/parietal meridian (phi = 0.52*PI) vs tucked submental hollow
            val k1UpX = eRx * sinCrown * sinTh
            val k1UpY = skullCenterY + eRy * sinCrown * cosTh
            val k1UpZ = skullCenterZ + eRz * cosCrown
            val k1LoX = ax * 0.78f
            val k1LoY = ay - 0.03f
            val k1LoZ = lerp(az, neckCenterZ + neckRz * 0.90f, 0.58f)
            kx[2] = lerp(k1LoX, k1UpX, upperW)
            ky[2] = lerp(k1LoY, k1UpY, upperW)
            kz[2] = lerp(k1LoZ, k1UpZ, upperW)

            // K2: True spherical posterior occiput meridian (phi = 0.80*PI) vs hyoid throat
            val k2UpX = eRx * 0.94f * sinOcc * sinTh
            val k2UpY = skullCenterY + eRy * 0.82f * sinOcc * cosTh - faceHalfH * 0.12f
            val k2UpZ = skullCenterZ + eRz * cosOcc
            val k2LoX = sinTh * neckRx * 1.04f
            val k2LoY = napeY + 0.02f
            val k2LoZ = neckCenterZ - cosTh * neckRz * 1.02f
            kx[3] = lerp(k2LoX, k2UpX, upperW)
            ky[3] = lerp(k2LoY, k2UpY, upperW)
            kz[3] = lerp(k2LoZ, k2UpZ, upperW)

            // K3: Upper neck collar
            kx[4] = sinTh * neckRx
            ky[4] = lerp(napeY - 0.14f, napeY + 0.06f, upperW)
            kz[4] = neckCenterZ - cosTh * neckRz

            // K4: Collarbone neck base (duplicated for C1 endpoint clamp)
            kx[5] = sinTh * neckRx * 1.15f
            ky[5] = neckBaseY
            kz[5] = neckCenterZ - cosTh * neckRz * 1.12f
            kx[6] = kx[5]; ky[6] = ky[5]; kz[6] = kz[5]

            // Sculpted auricles (ears) positioned directly behind jawline (|th| ~ 1.62 rad)
            val earAngDist = abs(abs(th) - 1.62f)
            val earEnvSide = if (earAngDist < 0.28f) exp(-((earAngDist / 0.28f).let { it * it * 2.8f })) else 0f
            val sideSign = if (sinTh >= 0f) 1f else -1f

            for (r in 1..numRings) {
                val t = r.toFloat() / (numRings + 1).toFloat() // 0.043 .. 0.957
                val s = t * 4f
                val seg = s.toInt().coerceIn(0, 3)
                val u = s - seg

                var px = catmull(kx[seg], kx[seg + 1], kx[seg + 2], kx[seg + 3], u)
                var py = catmull(ky[seg], ky[seg + 1], ky[seg + 2], ky[seg + 3], u)
                var pz = catmull(kz[seg], kz[seg + 1], kz[seg + 2], kz[seg + 3], u)

                if (earEnvSide > 0.02f && abs(t - 0.16f) < 0.11f) {
                    val vEar = (t - 0.16f) / 0.11f
                    val earEnv = earEnvSide * exp(-(vEar * vEar * 3.0f))
                    val helix = 0.75f + 0.25f * cos((vEar - 0.30f) * PI.toFloat())
                    px += sideSign * headW * 0.135f * earEnv * helix
                    pz -= headW * 0.035f * earEnv
                    py += faceHalfH * 0.025f * earEnv
                }

                val vi = ringBaseIdx + (r - 1) * ringM + j
                vx[vi] = px
                vy[vi] = py
                vz[vi] = pz

                // Matching radial polar UV coordinate (guaranteed 100% aligned with bakeSeamlessTexture!)
                val rUv = lerp(uvDist0, 0.475f, t)
                vu[vi] = (uvCenterU + uvCos * rUv).coerceIn(0.02f, 0.98f)
                vv[vi] = (uvCenterV + uvSin * rUv).coerceIn(0.02f, 0.98f)

                // Matched fallback vertex colors for non-textured OBJ viewers
                val upMask = smoothstep(-0.35f, 0.15f, cosTh)
                val hairFade = smoothstep(0.02f, 0.16f, t) * (1f - smoothstep(0.64f, 0.86f, t))
                val hairW = (upMask * hairFade).coerceIn(0f, 1f)
                val neckW = max((1f - upMask) * smoothstep(0.14f, 0.65f, t), smoothstep(0.68f, 0.90f, t)).coerceIn(0f, 1f)
                val edgeSkinW = smoothstep(0.04f, 0.38f, t)
                val lSkinR = lerp(anchorR[j], lerp(skinRgb[0], neckRgb[0], neckW), edgeSkinW)
                val lSkinG = lerp(anchorG[j], lerp(skinRgb[1], neckRgb[1], neckW), edgeSkinW)
                val lSkinB = lerp(anchorB[j], lerp(skinRgb[2], neckRgb[2], neckW), edgeSkinW)
                vr[vi] = lerp(lSkinR, hairRgb[0], hairW).coerceIn(0f, 1f)
                vg[vi] = lerp(lSkinG, hairRgb[1], hairW).coerceIn(0f, 1f)
                vb[vi] = lerp(lSkinB, hairRgb[2], hairW).coerceIn(0f, 1f)
            }
        }

        // 3. Closed flat neck base center pole (initialized before smoothing so neck ring connects cleanly)
        vx[poleIdx] = 0f
        vy[poleIdx] = neckBaseY - 0.02f
        vz[poleIdx] = neckCenterZ
        vu[poleIdx] = uvCenterU
        vv[poleIdx] = (uvCenterV + 0.475f).coerceIn(0.02f, 0.98f)
        vr[poleIdx] = neckRgb[0] * 0.72f
        vg[poleIdx] = neckRgb[1] * 0.72f
        vb[poleIdx] = neckRgb[2] * 0.72f

        // 3b. 3 passes of gentle Laplacian smoothing on cranium/neck rings (eliminates brow/jaw/neck kinks cleanly)
        val tmpX = FloatArray(numRings * ringM)
        val tmpY = FloatArray(numRings * ringM)
        val tmpZ = FloatArray(numRings * ringM)
        repeat(3) {
            for (r in 0 until numRings) {
                val rPrev = if (r > 0) r - 1 else -1
                val rNext = if (r + 1 < numRings) r + 1 else -1
                for (j in 0 until ringM) {
                    val vi = ringBaseIdx + r * ringM + j
                    val outI = r * ringM + j
                    if (r == numRings - 1) {
                        tmpX[outI] = vx[vi]; tmpY[outI] = vy[vi]; tmpZ[outI] = vz[vi]
                        continue
                    }
                    val jL = (j - 1 + ringM) % ringM
                    val jR = (j + 1) % ringM
                    val viL = ringBaseIdx + r * ringM + jL
                    val viR = ringBaseIdx + r * ringM + jR

                    val prevX = if (rPrev >= 0) vx[ringBaseIdx + rPrev * ringM + j] else anchorX[j]
                    val prevY = if (rPrev >= 0) vy[ringBaseIdx + rPrev * ringM + j] else anchorY[j]
                    val prevZ = if (rPrev >= 0) vz[ringBaseIdx + rPrev * ringM + j] else anchorZ[j]

                    val nextX = vx[ringBaseIdx + rNext * ringM + j]
                    val nextY = vy[ringBaseIdx + rNext * ringM + j]
                    val nextZ = vz[ringBaseIdx + rNext * ringM + j]

                    val avgX = (vx[viL] + vx[viR] + prevX + nextX) * 0.25f
                    val avgY = (vy[viL] + vy[viR] + prevY + nextY) * 0.25f
                    val avgZ = (vz[viL] + vz[viR] + prevZ + nextZ) * 0.25f

                    val th = anchorTheta[j]
                    val isEar = abs(abs(th) - 1.62f) < 0.25f && r in 1..6
                    val w = if (isEar) 0.16f else 0.42f
                    tmpX[outI] = lerp(vx[vi], avgX, w)
                    tmpY[outI] = lerp(vy[vi], avgY, w)
                    tmpZ[outI] = lerp(vz[vi], avgZ, w)
                }
            }
            for (i in tmpX.indices) {
                vx[ringBaseIdx + i] = tmpX[i]
                vy[ringBaseIdx + i] = tmpY[i]
                vz[ringBaseIdx + i] = tmpZ[i]
            }
        }

        // 4. Assemble ALL triangles with strictly outward CCW winding (manifold edge-canceling!)
        val bfmTrisCount = data.numTris
        val mouthCapTris = mLen
        val seamTris = oLen + ringM // 1 fan triangle per outerLoop edge + 1 bridge triangle per ring column
        val ringStripTris = (numRings - 1) * ringM * 2
        val baseCapTris = ringM
        val totalTris = bfmTrisCount + mouthCapTris + seamTris + ringStripTris + baseCapTris

        val tris = IntArray(totalTris * 3)
        System.arraycopy(data.tris, 0, tris, 0, bfmTrisCount * 3)
        var outPos = bfmTrisCount * 3

        // 4a. Cap mouth hole (cancels every directed boundary half-edge mouth[k] -> mouth[kNext])
        for (k in 0 until mLen) {
            val u = mouth[k]
            val v = mouth[(k + 1) % mLen]
            tris[outPos++] = v
            tris[outPos++] = u
            tris[outPos++] = mouthCenterIdx
        }

        // 4b. Watertight 579 -> 145 manifold transition strip (cancels every outerLoop[k] -> outerLoop[kNext])
        val bucketOf = IntArray(oLen)
        for (j in 0 until ringM) {
            val start = segStart[j]
            val end = if (j + 1 < ringM) segStart[j + 1] else oLen
            for (k in start until end) bucketOf[k] = j
        }
        for (k in 0 until oLen) {
            val kNext = (k + 1) % oLen
            val u = outer[k]
            val v = outer[kNext]
            val j = bucketOf[k]
            val jNext = bucketOf[kNext]
            val r1j = ringBaseIdx + j
            tris[outPos++] = v
            tris[outPos++] = u
            tris[outPos++] = r1j
            if (jNext != j) {
                val r1jNext = ringBaseIdx + jNext
                tris[outPos++] = v
                tris[outPos++] = r1j
                tris[outPos++] = r1jNext
            }
        }

        // 4c. Rings r = 1..numRings-1 stitched to r+1
        for (r in 0 until numRings - 1) {
            val curRow = ringBaseIdx + r * ringM
            val nxtRow = ringBaseIdx + (r + 1) * ringM
            for (j in 0 until ringM) {
                val jNext = (j + 1) % ringM
                val a = curRow + j
                val b = curRow + jNext
                val c = nxtRow + jNext
                val d = nxtRow + j
                // Ring 1 edges run in direction b -> a on outside, so quad (b, a, d) and (b, d, c) preserves outward CCW!
                tris[outPos++] = b
                tris[outPos++] = a
                tris[outPos++] = d
                tris[outPos++] = b
                tris[outPos++] = d
                tris[outPos++] = c
            }
        }

        // 4d. Cap neck base to poleIdx
        val lastRow = ringBaseIdx + (numRings - 1) * ringM
        for (j in 0 until ringM) {
            val jNext = (j + 1) % ringM
            tris[outPos++] = lastRow + jNext
            tris[outPos++] = lastRow + j
            tris[outPos++] = poleIdx
        }

        val finalTris = if (outPos == tris.size) tris else tris.copyOf(outPos)
        val (vnx, vny, vnz) = GlbObjExporter.computeSmoothNormals(vx, vy, vz, finalTris)

        return DenseHead3DStore.DenseMesh(
            id = DenseHead3DStore.nextId(),
            vx = vx,
            vy = vy,
            vz = vz,
            vu = vu,
            vv = vv,
            vr = vr,
            vg = vg,
            vb = vb,
            vnx = vnx,
            vny = vny,
            vnz = vnz,
            isFaceVertex = isFace,
            triangles = finalTris,
            faceVertexCount = nv,
            fullHead = true,
            texture = texBitmap,
            previewTriangles = finalTris,
            engineName = "3DDFA-V2 BFM",
            inferenceMs = inferenceMs,
        )
    }

    private fun sampleBilinearRgb(
        pixels: IntArray,
        w: Int,
        h: Int,
        fx: Float,
        fy: Float,
        outR: FloatArray,
        outG: FloatArray,
        outB: FloatArray,
        dstIdx: Int,
    ) {
        val cx = fx.coerceIn(0f, (w - 1).toFloat())
        val cy = fy.coerceIn(0f, (h - 1).toFloat())
        val x0 = floor(cx).toInt().coerceIn(0, w - 1)
        val y0 = floor(cy).toInt().coerceIn(0, h - 1)
        val x1 = (x0 + 1).coerceAtMost(w - 1)
        val y1 = (y0 + 1).coerceAtMost(h - 1)
        val wx1 = cx - x0; val wx0 = 1f - wx1
        val wy1 = cy - y0; val wy0 = 1f - wy1

        val p00 = pixels[y0 * w + x0]
        val p10 = pixels[y0 * w + x1]
        val p01 = pixels[y1 * w + x0]
        val p11 = pixels[y1 * w + x1]

        val w00 = wx0 * wy0; val w10 = wx1 * wy0; val w01 = wx0 * wy1; val w11 = wx1 * wy1
        val r = Color.red(p00) * w00 + Color.red(p10) * w10 + Color.red(p01) * w01 + Color.red(p11) * w11
        val g = Color.green(p00) * w00 + Color.green(p10) * w10 + Color.green(p01) * w01 + Color.green(p11) * w11
        val b = Color.blue(p00) * w00 + Color.blue(p10) * w10 + Color.blue(p01) * w01 + Color.blue(p11) * w11
        outR[dstIdx] = (r / 255f).coerceIn(0f, 1f)
        outG[dstIdx] = (g / 255f).coerceIn(0f, 1f)
        outB[dstIdx] = (b / 255f).coerceIn(0f, 1f)
    }

    private fun samplePatchRgb(
        pixels: IntArray,
        w: Int,
        h: Int,
        cx: Float,
        cy: Float,
        radius: Int,
    ): FloatArray {
        val ix = cx.roundToInt().coerceIn(0, w - 1)
        val iy = cy.roundToInt().coerceIn(0, h - 1)
        var sr = 0f; var sg = 0f; var sb = 0f; var cnt = 0
        for (dy in -radius..radius step 2) {
            val y = (iy + dy).coerceIn(0, h - 1)
            for (dx in -radius..radius step 2) {
                val x = (ix + dx).coerceIn(0, w - 1)
                val p = pixels[y * w + x]
                sr += Color.red(p); sg += Color.green(p); sb += Color.blue(p)
                cnt++
            }
        }
        val d = (cnt * 255f).coerceAtLeast(1f)
        return floatArrayOf(sr / d, sg / d, sb / d)
    }

    private fun lerp(a: Float, b: Float, t: Float) = a + (b - a) * t

    private fun smoothstep(edge0: Float, edge1: Float, x: Float): Float {
        val t = ((x - edge0) / (edge1 - edge0).coerceAtLeast(1e-5f)).coerceIn(0f, 1f)
        return t * t * (3f - 2f * t)
    }
}
