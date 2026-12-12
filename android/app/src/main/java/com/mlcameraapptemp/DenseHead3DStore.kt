package com.mlcameraapptemp

import android.graphics.Bitmap
import java.util.concurrent.atomic.AtomicInteger

/**
 * In-memory native store for heavy 3DMM meshes (~41k–165k vertices + 1024x1024 UV photo texture).
 * Avoids serializing 120k+ floats across the React Native JS bridge:
 * JS only holds a lightweight string `meshId`, while `FaceMesh3DView` and `GlbObjExporter`
 * read directly from native Kotlin memory.
 */
object DenseHead3DStore {

    /**
     * Unified 3DMM head/face mesh in standard right-handed Y-up (+Z forward, +X right) space.
     * Triangle winding is strictly outward CCW.
     * UV coordinates follow top-down glTF convention (u in [0..1] left->right, v in [0..1] top->bottom).
     */
    data class DenseMesh(
        val id: String,
        val vx: FloatArray,
        val vy: FloatArray,
        val vz: FloatArray,
        val vu: FloatArray,
        val vv: FloatArray,
        val vr: FloatArray,
        val vg: FloatArray,
        val vb: FloatArray,
        val vnx: FloatArray, // precomputed smooth per-vertex normals for silky Gouraud preview
        val vny: FloatArray,
        val vnz: FloatArray,
        val isFaceVertex: BooleanArray,
        val triangles: IntArray, // flat [a0, b0, c0, a1, b1, c1, ...]
        val faceVertexCount: Int,
        val fullHead: Boolean,
        val texture: Bitmap?, // 1024x1024 HD UV photo atlas (may be null if unavailable)
        val previewTriangles: IntArray, // strided/decimated subset for 60fps interactive Canvas preview
        val engineName: String,
        val inferenceMs: Int,
    ) {
        val vertexCount: Int get() = vx.size
        val triangleCount: Int get() = triangles.size / 3
    }

    private val idCounter = AtomicInteger(1)
    private val lock = Any()
    private val cache = LinkedHashMap<String, DenseMesh>(4, 0.75f, true)
    private const val MAX_ENTRIES = 3

    fun nextId(): String = "m3dmm_${idCounter.getAndIncrement()}_${System.currentTimeMillis()}"

    fun put(mesh: DenseMesh): DenseMesh {
        synchronized(lock) {
            cache[mesh.id] = mesh
            while (cache.size > MAX_ENTRIES) {
                val oldestKey = cache.keys.first()
                if (oldestKey == mesh.id) break
                cache.remove(oldestKey)
            }
        }
        return mesh
    }

    fun get(id: String?): DenseMesh? {
        if (id.isNullOrEmpty()) return null
        synchronized(lock) {
            return cache[id]
        }
    }
}
