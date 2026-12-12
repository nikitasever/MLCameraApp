package com.mlcameraapptemp

import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import kotlin.math.PI
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Stitches a full anatomical 3D head shell (upper forehead, hairline, temples,
 * cranium/skull, ears, and neck) seamlessly onto the user's real 478 MediaPipe 3D face landmarks.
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
        val triangles: Array<IntArray>,
        val shellEdges: IntArray, // extra wireframe edges for forehead/head shell
        val faceVertexCount: Int,
    )

    /**
     * Build a unified centered 3D mesh from normalized MediaPipe landmarks [x0, y0, z0, ...].
     * Coordinates are in Y-down (screen/Android Canvas convention), +Z toward the viewer (nose forward).
     * When includeFullHead=true, seamlessly stitches upper forehead, full cranium, ears, and neck.
     */
    fun buildCenteredMesh(
        landmarks: FloatArray,
        aspectHeightOverWidth: Float,
        includeFullHead: Boolean,
    ): MeshData {
        val faceCount = landmarks.size / 3
        require(faceCount >= 468) { "Need at least 468 landmarks" }

        // Compute face center & span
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
        var maxSpan = 0.001f
        for (i in 0 until faceCount) {
            val x = landmarks[i * 3] - meanX
            val y = (landmarks[i * 3 + 1] - meanY) * aspectHeightOverWidth
            val z = -(landmarks[i * 3 + 2] - meanZ) * 1.15f // +Z toward viewer
            rawX[i] = x
            rawY[i] = y
            rawZ[i] = z
            val r = sqrt(x * x + y * y + z * z)
            if (r > maxSpan) maxSpan = r
        }

        val inv = 1f / maxSpan
        for (i in 0 until faceCount) {
            rawX[i] *= inv
            rawY[i] *= inv
            rawZ[i] *= inv
        }

        if (!includeFullHead) {
            return MeshData(
                vx = rawX,
                vy = rawY,
                vz = rawZ,
                triangles = FaceMeshTopology.triangles,
                shellEdges = IntArray(0),
                faceVertexCount = faceCount,
            )
        }

        // Measure user's exact face proportions in normalized space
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

        // Face center reference for cranial extrusion
        val midX = (rawX[234] + rawX[454]) * 0.5f
        val midY = (rawY[10] + rawY[152]) * 0.5f
        val midZ = (rawZ[234] + rawZ[454]) * 0.5f

        // Estimate 3D face basis vectors (right, down, forward) from key landmarks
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

        // Forward = down x right (points toward nose tip +Z)
        var fx = dy * rz - dz * ry
        var fy = dz * rx - dx * rz
        var fz = dx * ry - dy * rx
        val fLen = sqrt(fx * fx + fy * fy + fz * fz).coerceAtLeast(1e-4f)
        fx /= fLen; fy /= fLen; fz /= fLen
        if (fz < 0f) {
            fx = -fx; fy = -fy; fz = -fz
        }

        // Compute angular parameter around face oval (0 = top forehead #10, PI = chin #152)
        val ovalAngles = FloatArray(nOval)
        for (k in 0 until nOval) {
            val idx = oval[k]
            val px = rawX[idx] - midX
            val py = rawY[idx] - midY
            val pz = rawZ[idx] - midZ
            val localRight = px * rx + py * ry + pz * rz
            val localUp = -(px * dx + py * dy + pz * dz)
            ovalAngles[k] = atan2(localRight, localUp) // 0 at top forehead, ±PI/2 at cheeks, ±PI at chin
        }

        // Dynamic lists for appended head shell + ears + neck vertices & triangles
        val xs = ArrayList<Float>(faceCount + 360)
        val ys = ArrayList<Float>(faceCount + 360)
        val zs = ArrayList<Float>(faceCount + 360)
        for (i in 0 until faceCount) {
            xs.add(rawX[i]); ys.add(rawY[i]); zs.add(rawZ[i])
        }

        val allTris = ArrayList<IntArray>(FaceMeshTopology.triangles.size + 700)
        for (t in FaceMeshTopology.triangles) allTris.add(t)
        val extraEdges = ArrayList<Int>(1600)

        // 5 concentric cranial rings sweeping from FACE_OVAL -> upper forehead -> full cranium -> occiput
        // Parameters per ring:
        //   backDepth: shift backward along -forward (in multiples of faceW)
        //   foreheadLift: extra upward extension at top forehead (cos > 0)
        //   crownWidth: horizontal scale factor relative to oval radial width
        //   crownHeight: vertical scale factor relative to oval radial height
        data class RingSpec(
            val backDepth: Float,
            val foreheadLift: Float,
            val sideExpand: Float,
            val scaleX: Float,
            val scaleY: Float,
            val earBump: Float,
        )

        val specs = listOf(
            // Ring 1: Upper forehead / hairline + temples + under-jaw rim
            RingSpec(backDepth = 0.17f, foreheadLift = 0.25f, sideExpand = 0.08f, scaleX = 1.07f, scaleY = 1.04f, earBump = 0.0f),
            // Ring 2: Top of skull front + ear plane + sub-mental jaw
            RingSpec(backDepth = 0.44f, foreheadLift = 0.36f, sideExpand = 0.14f, scaleX = 1.12f, scaleY = 1.02f, earBump = 0.10f),
            // Ring 3: Mid cranium / parietal dome
            RingSpec(backDepth = 0.78f, foreheadLift = 0.30f, sideExpand = 0.10f, scaleX = 1.04f, scaleY = 0.94f, earBump = 0.0f),
            // Ring 4: Rear skull / occipital curve
            RingSpec(backDepth = 1.06f, foreheadLift = 0.18f, sideExpand = 0.02f, scaleX = 0.78f, scaleY = 0.72f, earBump = 0.0f),
            // Ring 5: Back skull cap before closing pole
            RingSpec(backDepth = 1.22f, foreheadLift = 0.08f, sideExpand = 0.0f, scaleX = 0.40f, scaleY = 0.38f, earBump = 0.0f),
        )

        val ringIndices = ArrayList<IntArray>(specs.size + 1)
        ringIndices.add(oval) // Ring 0 = real FACE_OVAL

        for (spec in specs) {
            val ring = IntArray(nOval)
            for (k in 0 until nOval) {
                val idx = oval[k]
                val theta = ovalAngles[k]
                val topWeight = max(0f, cos(theta)).pow(1.4f)      // 1 at forehead #10, 0 below eyes
                val sideWeight = sin(theta).let { it * it }        // 1 at temples/ears, 0 at top & chin
                val chinWeight = max(0f, -cos(theta)).pow(1.5f)    // 1 at chin #152

                // Local coords of oval point relative to face center
                val px = rawX[idx] - midX
                val py = rawY[idx] - midY
                val pz = rawZ[idx] - midZ
                val lr = px * rx + py * ry + pz * rz
                val ld = px * dx + py * dy + pz * dz
                val lf = px * fx + py * fy + pz * fz

                // Smoothly sculpt cranial profile from the real oval point
                var newR = lr * spec.scaleX + (if (lr >= 0f) 1f else -1f) * sideWeight * spec.sideExpand * faceW
                // Subtle anatomical ear protrusion on Ring 2 right behind cheeks (theta ~ ±85..105 deg)
                if (spec.earBump > 0f) {
                    val earZone = max(0f, 1f - ((Math.toDegrees(kotlin.math.abs(theta).toDouble()).toFloat() - 96f) / 22f).let { it * it })
                    newR += (if (lr >= 0f) 1f else -1f) * earZone * spec.earBump * faceW
                }

                // Extend forehead upward smoothly and tuck chin slightly upward toward neck base
                val newD = ld * spec.scaleY - topWeight * spec.foreheadLift * faceH - chinWeight * spec.backDepth * 0.16f * faceH
                val newF = (lf * (1f - spec.backDepth * 0.45f)) - spec.backDepth * faceW

                val wx = midX + rx * newR + dx * newD + fx * newF
                val wy = midY + ry * newR + dy * newD + fy * newF
                val wz = midZ + rz * newR + dz * newD + fz * newF

                ring[k] = xs.size
                xs.add(wx); ys.add(wy); zs.add(wz)
            }
            ringIndices.add(ring)
        }

        // Back-of-head closing pole
        val poleIdx = xs.size
        val poleBack = 1.28f * faceW
        val poleUp = 0.08f * faceH
        xs.add(midX - fx * poleBack - dx * poleUp)
        ys.add(midY - fy * poleBack - dy * poleUp)
        zs.add(midZ - fz * poleBack - dz * poleUp)

        // Stitch rings r -> r+1 with clean triangle strips + wireframe edges
        for (r in 0 until ringIndices.size - 1) {
            val r0 = ringIndices[r]
            val r1 = ringIndices[r + 1]
            for (k in 0 until nOval) {
                val kn = (k + 1) % nOval
                val a = r0[k]
                val b = r0[kn]
                val c = r1[kn]
                val d = r1[k]
                allTris.add(intArrayOf(a, b, c))
                allTris.add(intArrayOf(a, c, d))
                extraEdges.add(a); extraEdges.add(d)
                extraEdges.add(d); extraEdges.add(c)
            }
        }

        // Close last ring to rear pole
        val lastRing = ringIndices.last()
        for (k in 0 until nOval) {
            val kn = (k + 1) % nOval
            allTris.add(intArrayOf(lastRing[k], lastRing[kn], poleIdx))
            extraEdges.add(lastRing[k]); extraEdges.add(poleIdx)
        }

        // Add subtle 3D neck cylinder below jaw/occiput (2 rings of 16 vertices)
        val neckSegs = 16
        val neckR = faceW * 0.34f
        val neckBackOffset = 0.44f * faceW
        val neckTopY = faceH * 0.42f
        val neckBotY = faceH * 0.78f
        val neckTop = IntArray(neckSegs)
        val neckBot = IntArray(neckSegs)
        for (s in 0 until neckSegs) {
            val ang = (s * 2.0 * PI / neckSegs).toFloat()
            val nr = cos(ang) * neckR
            val nf = sin(ang) * neckR * 0.92f - neckBackOffset

            neckTop[s] = xs.size
            xs.add(midX + rx * nr + dx * neckTopY + fx * nf)
            ys.add(midY + ry * nr + dy * neckTopY + fy * nf)
            zs.add(midZ + rz * nr + dz * neckTopY + fz * nf)

            neckBot[s] = xs.size
            val flare = 1.15f
            xs.add(midX + rx * nr * flare + dx * neckBotY + fx * (nf - 0.04f * faceW))
            ys.add(midY + ry * nr * flare + dy * neckBotY + fy * (nf - 0.04f * faceW))
            zs.add(midZ + rz * nr * flare + dz * neckBotY + fz * (nf - 0.04f * faceW))
        }
        for (s in 0 until neckSegs) {
            val sn = (s + 1) % neckSegs
            allTris.add(intArrayOf(neckTop[s], neckTop[sn], neckBot[sn]))
            allTris.add(intArrayOf(neckTop[s], neckBot[sn], neckBot[s]))
            extraEdges.add(neckTop[s]); extraEdges.add(neckTop[sn])
            extraEdges.add(neckTop[s]); extraEdges.add(neckBot[s])
            extraEdges.add(neckBot[s]); extraEdges.add(neckBot[sn])
        }

        // Re-center whole head slightly in Z so 360-degree rotation spins right around the center of the head!
        val shiftBackZ = 0.42f * faceW
        val vxOut = FloatArray(xs.size)
        val vyOut = FloatArray(ys.size)
        val vzOut = FloatArray(zs.size)
        val scaleWhole = 0.82f // keep full head comfortably inside viewport
        for (i in xs.indices) {
            vxOut[i] = (xs[i] + fx * shiftBackZ) * scaleWhole
            vyOut[i] = (ys[i] + fy * shiftBackZ) * scaleWhole
            vzOut[i] = (zs[i] + fz * shiftBackZ) * scaleWhole
        }

        return MeshData(
            vx = vxOut,
            vy = vyOut,
            vz = vzOut,
            triangles = allTris.toTypedArray(),
            shellEdges = extraEdges.toIntArray(),
            faceVertexCount = faceCount,
        )
    }
}
