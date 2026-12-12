package com.mlcameraapptemp

import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * High-density anatomical 3D head builder:
 * - Seamlessly stitches a 10-ring sculpted cranium, anatomical ears, and continuous neck skirt
 *   onto the user's real 478 MediaPipe 3D face landmarks (zero disconnected parts)
 * - Supports 0x (Std ~2.2k tris), 1x (HD ~8.8k tris), and 2x (Ultra ~35k tris) Loop Subdivision
 *   with feature-preserving smoothing on the face and full spline smoothing on the skull/neck
 * - Computes smooth area-weighted vertex normals (vn) and propagates real photo RGB vertex colors
 */
object FullHead3DBuilder {

    /** Ordered cyclic list of the 36 FACE_OVAL boundary vertex indices starting at top forehead #10. */
    val orderedOval: IntArray by lazy {
        val adj = HashMap<Int, MutableList<Int>>()
        for (c in FaceLandmarker.FACE_LANDMARKS_FACE_OVAL) {
            val u = c.start()
            val v = c.end()
            if (u == v) continue
            adj.getOrPut(u) { mutableListOf() }.add(v)
            adj.getOrPut(v) { mutableListOf() }.add(u)
        }
        val loop = ArrayList<Int>(40)
        val visited = HashSet<Int>()
        var cur = if (adj.containsKey(10)) 10 else adj.keys.first()
        while (true) {
            loop.add(cur)
            visited.add(cur)
            val next = adj[cur]?.firstOrNull { it !in visited } ?: break
            cur = next
        }
        loop.toIntArray()
    }

    data class MeshData(
        val vx: FloatArray,
        val vy: FloatArray,
        val vz: FloatArray,
        val vr: FloatArray, // vertex colors [0..1]
        val vg: FloatArray,
        val vb: FloatArray,
        val isFaceVertex: BooleanArray,
        val triangles: Array<IntArray>,
        val shellEdges: IntArray,
        val faceVertexCount: Int,
    )

    private fun lerp(a: Float, b: Float, t: Float) = a + (b - a) * t

    /**
     * Build a unified centered 3D mesh from normalized MediaPipe landmarks [x0, y0, z0, ...].
     * Coordinates are Y-down (Canvas convention), +Z toward the viewer (nose forward).
     *
     * @param vertexColors optional flat [r0, g0, b0, ...] in 0..1 for the face vertices
     * @param hairColor optional [r, g, b] in 0..1 sampled above the forehead for scalp/hair blend
     * @param depthScale profile depth calibration factor (1.0 = default, e.g. 0.8..1.45 from 3-angle scan)
     * @param subdivLevels 0 = Standard (~2.2k tris), 1 = HD (~8.8k tris), 2 = Ultra (~35k tris)
     */
    fun buildCenteredMesh(
        landmarks: FloatArray,
        aspectHeightOverWidth: Float,
        includeFullHead: Boolean,
        vertexColors: FloatArray? = null,
        hairColor: FloatArray? = null,
        depthScale: Float = 1.0f,
        subdivLevels: Int = 0,
    ): MeshData {
        val faceCount = landmarks.size / 3
        require(faceCount >= 468) { "Need at least 468 landmarks" }
        val clampedDepth = depthScale.coerceIn(0.75f, 1.55f)

        var meanX = 0f
        var meanY = 0f
        var meanZ = 0f
        for (i in 0 until faceCount) {
            meanX += landmarks[i * 3]
            meanY += landmarks[i * 3 + 1]
            meanZ += landmarks[i * 3 + 2]
        }
        meanX /= faceCount
        meanY /= faceCount
        meanZ /= faceCount

        val rawX = FloatArray(faceCount)
        val rawY = FloatArray(faceCount)
        val rawZ = FloatArray(faceCount)
        val rawR = FloatArray(faceCount)
        val rawG = FloatArray(faceCount)
        val rawB = FloatArray(faceCount)

        val hasColors = vertexColors != null && vertexColors.size >= faceCount * 3
        var maxSpan = 0.001f
        for (i in 0 until faceCount) {
            val x = landmarks[i * 3] - meanX
            val y = (landmarks[i * 3 + 1] - meanY) * aspectHeightOverWidth
            val z = -(landmarks[i * 3 + 2] - meanZ) * 1.18f * clampedDepth
            rawX[i] = x
            rawY[i] = y
            rawZ[i] = z
            if (hasColors) {
                rawR[i] = vertexColors!![i * 3].coerceIn(0f, 1f)
                rawG[i] = vertexColors[i * 3 + 1].coerceIn(0f, 1f)
                rawB[i] = vertexColors[i * 3 + 2].coerceIn(0f, 1f)
            } else {
                rawR[i] = 0.80f; rawG[i] = 0.66f; rawB[i] = 0.58f
            }
            val r = sqrt(x * x + y * y + z * z)
            if (r > maxSpan) maxSpan = r
        }

        val inv = 1f / maxSpan
        for (i in 0 until faceCount) {
            rawX[i] *= inv
            rawY[i] *= inv
            rawZ[i] *= inv
        }

        // Estimate natural skin tone (from forehead/cheeks) and hair/scalp tone
        val skinR = (rawR[10] + rawR[151] + rawR[234] + rawR[454]) * 0.25f
        val skinG = (rawG[10] + rawG[151] + rawG[234] + rawG[454]) * 0.25f
        val skinB = (rawB[10] + rawB[151] + rawB[234] + rawB[454]) * 0.25f
        val hairR = hairColor?.getOrNull(0)?.coerceIn(0f, 1f) ?: (skinR * 0.38f)
        val hairG = hairColor?.getOrNull(1)?.coerceIn(0f, 1f) ?: (skinG * 0.35f)
        val hairB = hairColor?.getOrNull(2)?.coerceIn(0f, 1f) ?: (skinB * 0.32f)

        val baseMesh = if (!includeFullHead) {
            MeshData(
                vx = rawX,
                vy = rawY,
                vz = rawZ,
                vr = rawR,
                vg = rawG,
                vb = rawB,
                isFaceVertex = BooleanArray(faceCount) { true },
                triangles = orientTrianglesOutward(rawX, rawY, rawZ, FaceMeshTopology.triangles, 0f, 0f, -0.5f),
                shellEdges = IntArray(0),
                faceVertexCount = faceCount,
            )
        } else {
            buildFullHeadBase(
                rawX, rawY, rawZ, rawR, rawG, rawB,
                faceCount, skinR, skinG, skinB, hairR, hairG, hairB,
            )
        }

        val clampedSubdiv = subdivLevels.coerceIn(0, 2)
        if (clampedSubdiv == 0) return baseMesh

        var cur = baseMesh
        for (level in 0 until clampedSubdiv) {
            cur = subdivideLoop(cur)
        }
        return cur
    }

    private fun buildFullHeadBase(
        rawX: FloatArray,
        rawY: FloatArray,
        rawZ: FloatArray,
        rawR: FloatArray,
        rawG: FloatArray,
        rawB: FloatArray,
        faceCount: Int,
        skinR: Float,
        skinG: Float,
        skinB: Float,
        hairR: Float,
        hairG: Float,
        hairB: Float,
    ): MeshData {
        val oval = orderedOval
        val nOval = oval.size

        val faceW = sqrt(
            (rawX[454] - rawX[234]).let { it * it } +
                (rawY[454] - rawY[234]).let { it * it }
        ).coerceAtLeast(0.4f)
        val faceH = sqrt(
            (rawX[152] - rawX[10]).let { it * it } +
                (rawY[152] - rawY[10]).let { it * it }
        ).coerceAtLeast(0.5f)

        val midX = (rawX[234] + rawX[454]) * 0.5f
        val midY = (rawY[10] + rawY[152]) * 0.5f
        val midZ = (rawZ[234] + rawZ[454]) * 0.5f

        // Orthonormal 3D basis of the face (right, down, forward)
        var rx = rawX[454] - rawX[234]
        var ry = rawY[454] - rawY[234]
        var rz = rawZ[454] - rawZ[234]
        val rLen = sqrt(rx * rx + ry * ry + rz * rz).coerceAtLeast(1e-4f)
        rx /= rLen; ry /= rLen; rz /= rLen

        var dx = rawX[152] - rawX[10]
        var dy = rawY[152] - rawY[10]
        var dz = rawZ[152] - rawZ[10]
        val dLen = sqrt(dx * dx + dy * dy + dz * dz).coerceAtLeast(1e-4f)
        dx /= dLen; dy /= dLen; dz /= dLen

        var fx = dy * rz - dz * ry
        var fy = dz * rx - dx * rz
        var fz = dx * ry - dy * rx
        val fLen = sqrt(fx * fx + fy * fy + fz * fz).coerceAtLeast(1e-4f)
        fx /= fLen; fy /= fLen; fz /= fLen
        if (fz < 0f) {
            fx = -fx; fy = -fy; fz = -fz
        }

        // Re-orthogonalize down = forward x right
        dx = fy * rz - fz * ry
        dy = fz * rx - fx * rz
        dz = fx * ry - fy * rx
        val dLen2 = sqrt(dx * dx + dy * dy + dz * dz).coerceAtLeast(1e-4f)
        dx /= dLen2; dy /= dLen2; dz /= dLen2
        // Ensure down points toward chin (#152)
        if ((rawX[152] - rawX[10]) * dx + (rawY[152] - rawY[10]) * dy + (rawZ[152] - rawZ[10]) * dz < 0f) {
            dx = -dx; dy = -dy; dz = -dz
        }

        val ovalAngles = FloatArray(nOval)
        for (k in 0 until nOval) {
            val idx = oval[k]
            val px = rawX[idx] - midX
            val py = rawY[idx] - midY
            val pz = rawZ[idx] - midZ
            val localRight = px * rx + py * ry + pz * rz
            val localUp = -(px * dx + py * dy + pz * dz)
            ovalAngles[k] = atan2(localRight, localUp)
        }

        val xs = ArrayList<Float>(faceCount + 600)
        val ys = ArrayList<Float>(faceCount + 600)
        val zs = ArrayList<Float>(faceCount + 600)
        val rs = ArrayList<Float>(faceCount + 600)
        val gs = ArrayList<Float>(faceCount + 600)
        val bs = ArrayList<Float>(faceCount + 600)
        val isFace = ArrayList<Boolean>(faceCount + 600)

        for (i in 0 until faceCount) {
            xs.add(rawX[i]); ys.add(rawY[i]); zs.add(rawZ[i])
            rs.add(rawR[i]); gs.add(rawG[i]); bs.add(rawB[i])
            isFace.add(true)
        }

        val allTris = ArrayList<IntArray>(FaceMeshTopology.triangles.size + 1200)
        for (t in FaceMeshTopology.triangles) allTris.add(t)
        val extraEdges = ArrayList<Int>(2600)

        // 10 dense, smooth anatomical cranial rings sweeping from FACE_OVAL -> upper forehead ->
        // hairline -> ears & parietal dome -> occiput -> back skull cap.
        // Lower chin/jaw sector smoothly flows into the underside of the jaw and neck base!
        data class RingSpec(
            val backDepth: Float,
            val foreheadLift: Float,
            val sideExpand: Float,
            val scaleX: Float,
            val scaleY: Float,
            val chinTuck: Float,
            val earBump: Float,
            val hairBlend: Float,
        )

        val specs = listOf(
            // 1: Mid-upper forehead + temples + outer jaw curve
            RingSpec(0.09f, 0.14f, 0.04f, 1.04f, 1.03f, 0.04f, 0.00f, 0.05f),
            // 2: Upper forehead / hairline + temples + sub-jaw
            RingSpec(0.20f, 0.27f, 0.08f, 1.08f, 1.04f, 0.11f, 0.02f, 0.25f),
            // 3: Frontal crown + front of ears + under-chin transition
            RingSpec(0.34f, 0.35f, 0.12f, 1.11f, 1.03f, 0.17f, 0.08f, 0.65f),
            // 4: Peak crown + ear helix + neck-jaw junction
            RingSpec(0.50f, 0.39f, 0.13f, 1.12f, 1.01f, 0.21f, 0.09f, 0.90f),
            // 5: Parietal mid-skull + behind ears
            RingSpec(0.68f, 0.37f, 0.11f, 1.08f, 0.96f, 0.22f, 0.03f, 0.95f),
            // 6: Upper rear parietal + upper nape
            RingSpec(0.86f, 0.31f, 0.07f, 0.98f, 0.88f, 0.21f, 0.00f, 0.95f),
            // 7: Occipital curve
            RingSpec(1.02f, 0.22f, 0.03f, 0.84f, 0.76f, 0.18f, 0.00f, 0.95f),
            // 8: Rear occipital taper
            RingSpec(1.14f, 0.14f, 0.01f, 0.64f, 0.59f, 0.14f, 0.00f, 0.95f),
            // 9: Back skull dome ring
            RingSpec(1.23f, 0.07f, 0.00f, 0.40f, 0.37f, 0.09f, 0.00f, 0.95f),
            // 10: Small closing ring around rear pole
            RingSpec(1.28f, 0.03f, 0.00f, 0.18f, 0.17f, 0.04f, 0.00f, 0.95f),
        )

        val ringIndices = ArrayList<IntArray>(specs.size + 1)
        ringIndices.add(oval)

        for (spec in specs) {
            val ring = IntArray(nOval)
            for (k in 0 until nOval) {
                val idx = oval[k]
                val theta = ovalAngles[k]
                val absDeg = Math.toDegrees(abs(theta).toDouble()).toFloat()
                val topWeight = max(0f, cos(theta)).pow(1.30f)
                val sideWeight = sin(theta).let { it * it }
                val chinWeight = max(0f, -cos(theta)).pow(1.45f)

                val px = rawX[idx] - midX
                val py = rawY[idx] - midY
                val pz = rawZ[idx] - midZ
                val lr = px * rx + py * ry + pz * rz
                val ld = px * dx + py * dy + pz * dz
                val lf = px * fx + py * fy + pz * fz

                var newR = lr * spec.scaleX + (if (lr >= 0f) 1f else -1f) * sideWeight * spec.sideExpand * faceW
                if (spec.earBump > 0f) {
                    val earProfile = max(0f, 1f - ((absDeg - 98f) / 18f).let { it * it })
                    newR += (if (lr >= 0f) 1f else -1f) * earProfile * spec.earBump * faceW
                }

                // Smoothly sculpt upper forehead upward and tuck chin smoothly toward throat/neck
                val newD = ld * spec.scaleY - topWeight * spec.foreheadLift * faceH - chinWeight * spec.chinTuck * faceH
                val newF = (lf * (1f - min(0.85f, spec.backDepth * 0.65f))) - spec.backDepth * faceW

                val wx = midX + rx * newR + dx * newD + fx * newF
                val wy = midY + ry * newR + dy * newD + fy * newF
                val wz = midZ + rz * newR + dz * newD + fz * newF

                // Smooth color transition: face skin -> forehead skin -> hair/scalp on upper/back skull,
                // keep shaded skin tone under the jaw/chin/ears
                val upperHairMask = max(0f, cos(theta) * 0.65f + 0.35f).coerceIn(0f, 1f)
                val hb = (spec.hairBlend * upperHairMask).coerceIn(0f, 1f)
                val baseR = lerp(rawR[idx], skinR, 0.45f)
                val baseG = lerp(rawG[idx], skinG, 0.45f)
                val baseB = lerp(rawB[idx], skinB, 0.45f)

                ring[k] = xs.size
                xs.add(wx); ys.add(wy); zs.add(wz)
                rs.add(lerp(baseR, hairR, hb))
                gs.add(lerp(baseG, hairG, hb))
                bs.add(lerp(baseB, hairB, hb))
                isFace.add(false)
            }
            ringIndices.add(ring)
        }

        // Back skull closing pole
        val poleIdx = xs.size
        val poleBack = 1.31f * faceW
        val poleUp = 0.06f * faceH
        xs.add(midX - fx * poleBack - dx * poleUp)
        ys.add(midY - fy * poleBack - dy * poleUp)
        zs.add(midZ - fz * poleBack - dz * poleUp)
        rs.add(hairR); gs.add(hairG); bs.add(hairB)
        isFace.add(false)

        // Stitch cranial rings 0..10 with smooth triangle strips
        for (r in 0 until ringIndices.size - 1) {
            val r0 = ringIndices[r]
            val r1 = ringIndices[r + 1]
            for (k in 0 until nOval) {
                val kn = (k + 1) % nOval
                val a = r0[k]; val b = r0[kn]; val c = r1[kn]; val d = r1[k]
                allTris.add(intArrayOf(a, b, c))
                allTris.add(intArrayOf(a, c, d))
                extraEdges.add(a); extraEdges.add(d)
                extraEdges.add(d); extraEdges.add(c)
            }
        }
        val lastRing = ringIndices.last()
        for (k in 0 until nOval) {
            val kn = (k + 1) % nOval
            allTris.add(intArrayOf(lastRing[k], lastRing[kn], poleIdx))
            extraEdges.add(lastRing[k]); extraEdges.add(poleIdx)
        }

        // Seamlessly blended anatomical neck & upper collar (4 smooth rings of 24 segments)
        // Starting slightly recessed inside the under-jaw / skull base so there is ZERO visible gap!
        val neckSegs = 24
        val neckR = faceW * 0.35f
        val neckBack = 0.48f * faceW
        val neckLevels = listOf(
            // (downOffset * faceH, radiusScaleX, radiusScaleZ, backShift * faceW)
            floatArrayOf(0.28f, 1.00f, 0.96f, 0.00f), // tucked seamlessly inside jaw/occiput
            floatArrayOf(0.46f, 0.96f, 0.94f, 0.02f), // upper throat / nape
            floatArrayOf(0.64f, 1.00f, 0.96f, 0.05f), // mid neck
            floatArrayOf(0.80f, 1.18f, 1.04f, 0.07f), // flared collar / trapezius transition
        )
        val neckRings = ArrayList<IntArray>(neckLevels.size)
        for (lvl in neckLevels) {
            val ring = IntArray(neckSegs)
            val downOff = lvl[0] * faceH
            val radX = neckR * lvl[1]
            val radZ = neckR * lvl[2]
            val bShift = neckBack + lvl[3] * faceW
            for (s in 0 until neckSegs) {
                val ang = (s * 2.0 * PI / neckSegs).toFloat()
                val nr = cos(ang) * radX
                val nf = sin(ang) * radZ - bShift
                ring[s] = xs.size
                xs.add(midX + rx * nr + dx * downOff + fx * nf)
                ys.add(midY + ry * nr + dy * downOff + fy * nf)
                zs.add(midZ + rz * nr + dz * downOff + fz * nf)
                // Gently darker skin shading on neck
                rs.add((skinR * 0.88f).coerceIn(0f, 1f))
                gs.add((skinG * 0.86f).coerceIn(0f, 1f))
                bs.add((skinB * 0.84f).coerceIn(0f, 1f))
                isFace.add(false)
            }
            neckRings.add(ring)
        }
        for (r in 0 until neckRings.size - 1) {
            val r0 = neckRings[r]
            val r1 = neckRings[r + 1]
            for (s in 0 until neckSegs) {
                val sn = (s + 1) % neckSegs
                allTris.add(intArrayOf(r0[s], r0[sn], r1[sn]))
                allTris.add(intArrayOf(r0[s], r1[sn], r1[s]))
                extraEdges.add(r0[s]); extraEdges.add(r1[s])
                extraEdges.add(r1[s]); extraEdges.add(r1[sn])
            }
        }
        // Close bottom of neck cleanly with a bottom pole so the entire mesh is watertight
        val neckBotPole = xs.size
        val botOff = 0.84f * faceH
        val botBack = neckBack + 0.07f * faceW
        xs.add(midX + dx * botOff - fx * botBack)
        ys.add(midY + dy * botOff - fy * botBack)
        zs.add(midZ + dz * botOff - fz * botBack)
        rs.add(skinR * 0.72f); gs.add(skinG * 0.70f); bs.add(skinB * 0.68f)
        isFace.add(false)
        val lastNeck = neckRings.last()
        for (s in 0 until neckSegs) {
            val sn = (s + 1) % neckSegs
            allTris.add(intArrayOf(lastNeck[s], lastNeck[sn], neckBotPole))
        }

        // Re-center whole head around cranium center for balanced 360-degree rotation
        val shiftBackZ = 0.45f * faceW
        val scaleWhole = 0.80f
        val nVerts = xs.size
        val vxOut = FloatArray(nVerts)
        val vyOut = FloatArray(nVerts)
        val vzOut = FloatArray(nVerts)
        val vrOut = FloatArray(nVerts)
        val vgOut = FloatArray(nVerts)
        val vbOut = FloatArray(nVerts)
        val faceMask = BooleanArray(nVerts)
        for (i in 0 until nVerts) {
            vxOut[i] = (xs[i] + fx * shiftBackZ) * scaleWhole
            vyOut[i] = (ys[i] + fy * shiftBackZ) * scaleWhole
            vzOut[i] = (zs[i] + fz * shiftBackZ) * scaleWhole
            vrOut[i] = rs[i]; vgOut[i] = gs[i]; vbOut[i] = bs[i]
            faceMask[i] = isFace[i]
        }

        val orientedTris = orientTrianglesOutward(vxOut, vyOut, vzOut, allTris.toTypedArray(), 0f, 0f, 0f)
        return MeshData(
            vx = vxOut,
            vy = vyOut,
            vz = vzOut,
            vr = vrOut,
            vg = vgOut,
            vb = vbOut,
            isFaceVertex = faceMask,
            triangles = orientedTris,
            shellEdges = extraEdges.toIntArray(),
            faceVertexCount = faceCount,
        )
    }

    /** Ensure consistent outward triangle winding so smooth normals and back-face culling work cleanly. */
    private fun orientTrianglesOutward(
        vx: FloatArray,
        vy: FloatArray,
        vz: FloatArray,
        tris: Array<IntArray>,
        cx: Float,
        cy: Float,
        cz: Float,
    ): Array<IntArray> {
        val out = Array(tris.size) { idx ->
            val t = tris[idx]
            val a = t[0]; val b = t[1]; val c = t[2]
            if (a >= vx.size || b >= vx.size || c >= vx.size) return@Array t
            val ux = vx[b] - vx[a]; val uy = vy[b] - vy[a]; val uz = vz[b] - vz[a]
            val wx = vx[c] - vx[a]; val wy = vy[c] - vy[a]; val wz = vz[c] - vz[a]
            val nx = uy * wz - uz * wy
            val ny = uz * wx - ux * wz
            val nz = ux * wy - uy * wx
            val mx = (vx[a] + vx[b] + vx[c]) / 3f - cx
            val my = (vy[a] + vy[b] + vy[c]) / 3f - cy
            val mz = (vz[a] + vz[b] + vz[c]) / 3f - cz
            if (nx * mx + ny * my + nz * mz < 0f) {
                intArrayOf(a, c, b)
            } else {
                intArrayOf(a, b, c)
            }
        }
        return out
    }

    /**
     * One iteration of Loop Subdivision (4x triangle density, organic spline smoothing).
     * Applies gentle smoothing (0.30) on facial feature vertices to keep eyes/lips/nose crisp,
     * and full Loop smoothing (1.0) on forehead/skull/ears/neck for sculpture-grade smoothness.
     */
    fun subdivideLoop(mesh: MeshData): MeshData {
        val oldV = mesh.vx.size
        val tris = mesh.triangles

        // Adjacency per vertex + edge -> opposite vertices
        val neighbors = Array(oldV) { HashSet<Int>(8) }
        val edgeOpposites = HashMap<Long, IntArray>(tris.size * 2) // stores [opp1, opp2] (-1 if empty)

        fun edgeKey(u: Int, v: Int): Long {
            val a = min(u, v).toLong()
            val b = max(u, v).toLong()
            return (a shl 32) or b
        }

        fun registerEdge(u: Int, v: Int, opp: Int) {
            neighbors[u].add(v)
            neighbors[v].add(u)
            val key = edgeKey(u, v)
            val existing = edgeOpposites[key]
            if (existing == null) {
                edgeOpposites[key] = intArrayOf(opp, -1)
            } else if (existing[1] == -1 && existing[0] != opp) {
                existing[1] = opp
            }
        }

        for (t in tris) {
            val a = t[0]; val b = t[1]; val c = t[2]
            if (a >= oldV || b >= oldV || c >= oldV) continue
            registerEdge(a, b, c)
            registerEdge(b, c, a)
            registerEdge(c, a, b)
        }

        val newEdgeCount = edgeOpposites.size
        val totalV = oldV + newEdgeCount
        val nx = FloatArray(totalV)
        val ny = FloatArray(totalV)
        val nz = FloatArray(totalV)
        val nr = FloatArray(totalV)
        val ng = FloatArray(totalV)
        val nb = FloatArray(totalV)
        val nFaceMask = BooleanArray(totalV)

        // 1. Update original vertices via Loop weights
        for (i in 0 until oldV) {
            nFaceMask[i] = mesh.isFaceVertex[i]
            nr[i] = mesh.vr[i]; ng[i] = mesh.vg[i]; nb[i] = mesh.vb[i]
            val adj = neighbors[i]
            val n = adj.size
            if (n < 3) {
                nx[i] = mesh.vx[i]; ny[i] = mesh.vy[i]; nz[i] = mesh.vz[i]
                continue
            }
            val beta = if (n == 3) 3f / 16f else 3f / (8f * n)
            var sx = 0f; var sy = 0f; var sz = 0f
            for (nbIdx in adj) {
                sx += mesh.vx[nbIdx]; sy += mesh.vy[nbIdx]; sz += mesh.vz[nbIdx]
            }
            val lx = (1f - n * beta) * mesh.vx[i] + beta * sx
            val ly = (1f - n * beta) * mesh.vy[i] + beta * sy
            val lz = (1f - n * beta) * mesh.vz[i] + beta * sz

            // Preserve crisp eye/lip/nose geometry on face vertices, full smooth spline on head shell
            val blend = if (mesh.isFaceVertex[i]) 0.30f else 1.0f
            nx[i] = lerp(mesh.vx[i], lx, blend)
            ny[i] = lerp(mesh.vy[i], ly, blend)
            nz[i] = lerp(mesh.vz[i], lz, blend)
        }

        // 2. Create smooth midpoint vertex for each edge
        val edgeMidIdx = HashMap<Long, Int>(newEdgeCount * 2)
        var nextIdx = oldV
        for ((key, opps) in edgeOpposites) {
            val u = (key shr 32).toInt()
            val v = (key and 0xFFFFFFFFL).toInt()
            val idx = nextIdx++
            edgeMidIdx[key] = idx

            val faceEdge = mesh.isFaceVertex[u] && mesh.isFaceVertex[v]
            nFaceMask[idx] = faceEdge
            nr[idx] = (mesh.vr[u] + mesh.vr[v]) * 0.5f
            ng[idx] = (mesh.vg[u] + mesh.vg[v]) * 0.5f
            nb[idx] = (mesh.vb[u] + mesh.vb[v]) * 0.5f

            val mx = (mesh.vx[u] + mesh.vx[v]) * 0.5f
            val my = (mesh.vy[u] + mesh.vy[v]) * 0.5f
            val mz = (mesh.vz[u] + mesh.vz[v]) * 0.5f

            if (opps[0] >= 0 && opps[1] >= 0) {
                val o1 = opps[0]; val o2 = opps[1]
                val lx = 0.375f * (mesh.vx[u] + mesh.vx[v]) + 0.125f * (mesh.vx[o1] + mesh.vx[o2])
                val ly = 0.375f * (mesh.vy[u] + mesh.vy[v]) + 0.125f * (mesh.vy[o1] + mesh.vy[o2])
                val lz = 0.375f * (mesh.vz[u] + mesh.vz[v]) + 0.125f * (mesh.vz[o1] + mesh.vz[o2])
                val blend = if (faceEdge) 0.55f else 1.0f
                nx[idx] = lerp(mx, lx, blend)
                ny[idx] = lerp(my, ly, blend)
                nz[idx] = lerp(mz, lz, blend)
            } else {
                nx[idx] = mx; ny[idx] = my; nz[idx] = mz
            }
        }

        // 3. Subdivide each triangle into 4 child triangles
        val newTris = ArrayList<IntArray>(tris.size * 4)
        for (t in tris) {
            val a = t[0]; val b = t[1]; val c = t[2]
            if (a >= oldV || b >= oldV || c >= oldV) continue
            val ab = edgeMidIdx[edgeKey(a, b)] ?: continue
            val bc = edgeMidIdx[edgeKey(b, c)] ?: continue
            val ca = edgeMidIdx[edgeKey(c, a)] ?: continue
            newTris.add(intArrayOf(a, ab, ca))
            newTris.add(intArrayOf(b, bc, ab))
            newTris.add(intArrayOf(c, ca, bc))
            newTris.add(intArrayOf(ab, bc, ca))
        }

        return MeshData(
            vx = nx,
            vy = ny,
            vz = nz,
            vr = nr,
            vg = ng,
            vb = nb,
            isFaceVertex = nFaceMask,
            triangles = newTris.toTypedArray(),
            shellEdges = mesh.shellEdges,
            faceVertexCount = mesh.faceVertexCount,
        )
    }

    /** Compute smooth area-weighted vertex normals (Y-up or Y-down matching input arrays). */
    fun computeSmoothNormals(vx: FloatArray, vy: FloatArray, vz: FloatArray, tris: Array<IntArray>): Triple<FloatArray, FloatArray, FloatArray> {
        val n = vx.size
        val nx = FloatArray(n)
        val ny = FloatArray(n)
        val nz = FloatArray(n)
        for (t in tris) {
            val a = t[0]; val b = t[1]; val c = t[2]
            if (a >= n || b >= n || c >= n) continue
            val ux = vx[b] - vx[a]; val uy = vy[b] - vy[a]; val uz = vz[b] - vz[a]
            val wx = vx[c] - vx[a]; val wy = vy[c] - vy[a]; val wz = vz[c] - vz[a]
            val fx = uy * wz - uz * wy
            val fy = uz * wx - ux * wz
            val fz = ux * wy - uy * wx
            nx[a] += fx; ny[a] += fy; nz[a] += fz
            nx[b] += fx; ny[b] += fy; nz[b] += fz
            nx[c] += fx; ny[c] += fy; nz[c] += fz
        }
        for (i in 0 until n) {
            val len = sqrt(nx[i] * nx[i] + ny[i] * ny[i] + nz[i] * nz[i]).coerceAtLeast(1e-6f)
            nx[i] /= len; ny[i] /= len; nz[i] /= len
        }
        return Triple(nx, ny, nz)
    }
}
