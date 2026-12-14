package com.mlcameraapptemp

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import java.io.BufferedOutputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * High-precision 3D exporter for Dense 3DMM Head/Face meshes:
 * - Supports optional 1x feature-preserving Loop Subdivision (41k -> ~164k vertices, 82k -> ~328k triangles)
 *   with smooth propagation of positions, UV coordinates, and photo RGB vertex colors.
 * - Exports Binary glTF 2.0 (`.glb`): single self-contained binary file with embedded 1024x1024 HD
 *   JPEG UV photo texture, smooth area-weighted vertex normals, PBR material, and zero broken links.
 * - Exports Textured Wavefront `.obj` + `.mtl` + `.jpg` with `v x y z r g b`, `vt u v`, `vn nx ny nz`,
 *   and `f a/a/a b/b/b c/c/c` into Android Downloads.
 */
object GlbObjExporter {

    data class ExportResult(
        val fileName: String,
        val uri: String,
        val vertexCount: Int,
        val triangleCount: Int,
        val format: String,
        val companionFiles: List<String> = emptyList(),
    )

    private class ExportGeometry(
        val vx: FloatArray,
        val vy: FloatArray,
        val vz: FloatArray,
        val vu: FloatArray,
        val vv: FloatArray,
        val vr: FloatArray,
        val vg: FloatArray,
        val vb: FloatArray,
        val nx: FloatArray,
        val ny: FloatArray,
        val nz: FloatArray,
        val tris: IntArray, // flat [a, b, c, ...], outward CCW in Y-up (+Z forward)
    )

    /**
     * Prepare geometry (optionally applying 1x fast midpoint/Loop subdivision to ~164k vertices / ~328k tris)
     * and compute smooth area-weighted vertex normals.
     */
    private fun prepareGeometry(mesh: DenseHead3DStore.DenseMesh, ultraSubdiv: Boolean): ExportGeometry {
        val g = if (ultraSubdiv) subdivideOnce(mesh) else RawGeom(
            mesh.vx, mesh.vy, mesh.vz, mesh.vu, mesh.vv, mesh.vr, mesh.vg, mesh.vb, mesh.triangles
        )
        val (nx, ny, nz) = computeSmoothNormals(g.vx, g.vy, g.vz, g.tris)
        return ExportGeometry(g.vx, g.vy, g.vz, g.vu, g.vv, g.vr, g.vg, g.vb, nx, ny, nz, g.tris)
    }

    private class RawGeom(
        val vx: FloatArray,
        val vy: FloatArray,
        val vz: FloatArray,
        val vu: FloatArray,
        val vv: FloatArray,
        val vr: FloatArray,
        val vg: FloatArray,
        val vb: FloatArray,
        val tris: IntArray,
    )

    /**
     * Fast 1x Loop-style subdivision (4x triangle count: 82k -> ~328k tris, 41k -> ~164k verts)
     * that preserves crisp facial relief while smoothing curved cranium/neck geometry and propagating UVs.
     */
    private fun subdivideOnce(mesh: DenseHead3DStore.DenseMesh): RawGeom {
        val nOrig = mesh.vx.size
        val nTris = mesh.triangles.size / 3
        val maxEdges = nTris * 2 + 1024
        val edgeMap = HashMap<Long, Int>(maxEdges)
        val edgeOppA = IntArray(maxEdges) { -1 }
        val edgeOppB = IntArray(maxEdges) { -1 }
        val edgeU = IntArray(maxEdges)
        val edgeV = IntArray(maxEdges)
        var edgeCount = 0

        fun edgeKey(a: Int, b: Int): Long {
            val lo = if (a < b) a else b
            val hi = if (a < b) b else a
            return (lo.toLong() shl 32) or (hi.toLong() and 0xFFFFFFFFL)
        }

        fun getOrAddEdge(a: Int, b: Int, opp: Int): Int {
            val k = edgeKey(a, b)
            val existing = edgeMap[k]
            if (existing != null) {
                edgeOppB[existing] = opp
                return nOrig + existing
            }
            val idx = edgeCount++
            edgeMap[k] = idx
            edgeU[idx] = a
            edgeV[idx] = b
            edgeOppA[idx] = opp
            return nOrig + idx
        }

        val newTris = IntArray(nTris * 4 * 3)
        var tOut = 0
        for (ti in 0 until nTris) {
            val a = mesh.triangles[ti * 3]
            val b = mesh.triangles[ti * 3 + 1]
            val c = mesh.triangles[ti * 3 + 2]
            val ab = getOrAddEdge(a, b, c)
            val bc = getOrAddEdge(b, c, a)
            val ca = getOrAddEdge(c, a, b)

            newTris[tOut++] = a; newTris[tOut++] = ab; newTris[tOut++] = ca
            newTris[tOut++] = ab; newTris[tOut++] = b; newTris[tOut++] = bc
            newTris[tOut++] = ca; newTris[tOut++] = bc; newTris[tOut++] = c
            newTris[tOut++] = ab; newTris[tOut++] = bc; newTris[tOut++] = ca
        }

        val totalVerts = nOrig + edgeCount
        val vx = FloatArray(totalVerts)
        val vy = FloatArray(totalVerts)
        val vz = FloatArray(totalVerts)
        val vu = FloatArray(totalVerts)
        val vv = FloatArray(totalVerts)
        val vr = FloatArray(totalVerts)
        val vg = FloatArray(totalVerts)
        val vb = FloatArray(totalVerts)

        System.arraycopy(mesh.vx, 0, vx, 0, nOrig)
        System.arraycopy(mesh.vy, 0, vy, 0, nOrig)
        System.arraycopy(mesh.vz, 0, vz, 0, nOrig)
        System.arraycopy(mesh.vu, 0, vu, 0, nOrig)
        System.arraycopy(mesh.vv, 0, vv, 0, nOrig)
        System.arraycopy(mesh.vr, 0, vr, 0, nOrig)
        System.arraycopy(mesh.vg, 0, vg, 0, nOrig)
        System.arraycopy(mesh.vb, 0, vb, 0, nOrig)

        // Compute Loop edge vertices: 3/8*(u+v) + 1/8*(oppA+oppB) on interior edges (subtle 0.42/0.08 on face to keep micro-detail sharp)
        for (e in 0 until edgeCount) {
            val dst = nOrig + e
            val u = edgeU[e]
            val v = edgeV[e]
            val oa = edgeOppA[e]
            val ob = edgeOppB[e]
            if (oa >= 0 && ob >= 0) {
                val isFace = mesh.isFaceVertex[u] && mesh.isFaceVertex[v]
                val wEnd = if (isFace) 0.43f else 0.375f
                val wOpp = if (isFace) 0.07f else 0.125f
                vx[dst] = wEnd * (mesh.vx[u] + mesh.vx[v]) + wOpp * (mesh.vx[oa] + mesh.vx[ob])
                vy[dst] = wEnd * (mesh.vy[u] + mesh.vy[v]) + wOpp * (mesh.vy[oa] + mesh.vy[ob])
                vz[dst] = wEnd * (mesh.vz[u] + mesh.vz[v]) + wOpp * (mesh.vz[oa] + mesh.vz[ob])
            } else {
                vx[dst] = 0.5f * (mesh.vx[u] + mesh.vx[v])
                vy[dst] = 0.5f * (mesh.vy[u] + mesh.vy[v])
                vz[dst] = 0.5f * (mesh.vz[u] + mesh.vz[v])
            }
            vu[dst] = 0.5f * (mesh.vu[u] + mesh.vu[v])
            vv[dst] = 0.5f * (mesh.vv[u] + mesh.vv[v])
            vr[dst] = 0.5f * (mesh.vr[u] + mesh.vr[v])
            vg[dst] = 0.5f * (mesh.vg[u] + mesh.vg[v])
            vb[dst] = 0.5f * (mesh.vb[u] + mesh.vb[v])
        }

        // Gentle Loop relaxation on non-face cranium/neck vertices so back of head is glass-smooth
        val sumX = FloatArray(nOrig)
        val sumY = FloatArray(nOrig)
        val sumZ = FloatArray(nOrig)
        val deg = IntArray(nOrig)
        for (e in 0 until edgeCount) {
            val u = edgeU[e]; val v = edgeV[e]
            if (!mesh.isFaceVertex[u]) {
                sumX[u] += mesh.vx[v]; sumY[u] += mesh.vy[v]; sumZ[u] += mesh.vz[v]; deg[u]++
            }
            if (!mesh.isFaceVertex[v]) {
                sumX[v] += mesh.vx[u]; sumY[v] += mesh.vy[u]; sumZ[v] += mesh.vz[u]; deg[v]++
            }
        }
        for (i in 0 until nOrig) {
            if (!mesh.isFaceVertex[i] && deg[i] >= 3) {
                val n = deg[i].toFloat()
                val beta = if (deg[i] == 3) 3f / 16f else 3f / (8f * n)
                val keep = 1f - n * beta
                vx[i] = keep * mesh.vx[i] + beta * sumX[i]
                vy[i] = keep * mesh.vy[i] + beta * sumY[i]
                vz[i] = keep * mesh.vz[i] + beta * sumZ[i]
            }
        }

        return RawGeom(vx, vy, vz, vu, vv, vr, vg, vb, newTris)
    }

    fun computeSmoothNormals(
        vx: FloatArray,
        vy: FloatArray,
        vz: FloatArray,
        tris: IntArray,
    ): Triple<FloatArray, FloatArray, FloatArray> {
        val n = vx.size
        val nx = FloatArray(n)
        val ny = FloatArray(n)
        val nz = FloatArray(n)
        val nTris = tris.size / 3
        for (ti in 0 until nTris) {
            val a = tris[ti * 3]
            val b = tris[ti * 3 + 1]
            val c = tris[ti * 3 + 2]
            val abx = vx[b] - vx[a]; val aby = vy[b] - vy[a]; val abz = vz[b] - vz[a]
            val acx = vx[c] - vx[a]; val acy = vy[c] - vy[a]; val acz = vz[c] - vz[a]
            val cx = aby * acz - abz * acy
            val cy = abz * acx - abx * acz
            val cz = abx * acy - aby * acx
            nx[a] += cx; ny[a] += cy; nz[a] += cz
            nx[b] += cx; ny[b] += cy; nz[b] += cz
            nx[c] += cx; ny[c] += cy; nz[c] += cz
        }
        for (i in 0 until n) {
            val len = sqrt(nx[i] * nx[i] + ny[i] * ny[i] + nz[i] * nz[i])
            if (len > 1e-9f) {
                nx[i] /= len; ny[i] /= len; nz[i] /= len
            } else {
                nz[i] = 1f
            }
        }
        return Triple(nx, ny, nz)
    }

    /**
     * Export self-contained Binary glTF 2.0 (`.glb`) with embedded 1024x1024 JPEG UV photo texture,
     * smooth vertex normals, UVs, and PBR material into Android Downloads.
     */
    fun exportGlb(
        context: Context,
        mesh: DenseHead3DStore.DenseMesh,
        ultraSubdiv: Boolean,
    ): ExportResult {
        val g = prepareGeometry(mesh, ultraSubdiv)
        val vCount = g.vx.size
        val iCount = g.tris.size

        // Compute exact POSITION min/max (required by glTF 2.0 spec)
        var minX = Float.POSITIVE_INFINITY; var maxX = Float.NEGATIVE_INFINITY
        var minY = Float.POSITIVE_INFINITY; var maxY = Float.NEGATIVE_INFINITY
        var minZ = Float.POSITIVE_INFINITY; var maxZ = Float.NEGATIVE_INFINITY
        for (i in 0 until vCount) {
            val x = g.vx[i]; val y = g.vy[i]; val z = g.vz[i]
            if (x < minX) minX = x; if (x > maxX) maxX = x
            if (y < minY) minY = y; if (y > maxY) maxY = y
            if (z < minZ) minZ = z; if (z > maxZ) maxZ = z
        }

        // Encode embedded JPEG photo texture (1024x1024, quality 92)
        val jpegBytes = mesh.texture?.let { bmp ->
            ByteArrayOutputStream().use { bos ->
                bmp.compress(Bitmap.CompressFormat.JPEG, 92, bos)
                bos.toByteArray()
            }
        } ?: ByteArray(0)
        val hasTexture = jpegBytes.isNotEmpty()

        // Buffer view byte lengths & 4-byte-aligned offsets
        // Textured models (faces) use View 2 = TEXCOORD_0 (VEC2); volumetric objects use View 2 = COLOR_0 (VEC3 linear RGB)
        val posBytes = vCount * 12
        val normBytes = vCount * 12
        val attr2Bytes = if (hasTexture) vCount * 8 else vCount * 12
        val idxBytes = iCount * 4
        val texPad = (4 - (jpegBytes.size % 4)) % 4
        val posOff = 0
        val normOff = posOff + posBytes
        val attr2Off = normOff + normBytes
        val idxOff = attr2Off + attr2Bytes
        val texOff = idxOff + idxBytes
        val binLength = texOff + (if (hasTexture) jpegBytes.size + texPad else 0)

        val meshNodeName = if (hasTexture) "Head3DMM" else "Object3DScan"
        val jsonStr = buildString {
            append("""{"asset":{"version":"2.0","generator":"ML Camera 3D Studio"},""")
            append(""""scene":0,"scenes":[{"nodes":[0]}],""")
            append(""""nodes":[{"name":"$meshNodeName","mesh":0}],""")
            if (hasTexture) {
                append(""""materials":[{"name":"PhotoHeadMat","pbrMetallicRoughness":{"baseColorTexture":{"index":0},"metallicFactor":0.0,"roughnessFactor":0.72},"doubleSided":false}],""")
                append(""""textures":[{"sampler":0,"source":0}],""")
                append(""""samplers":[{"magFilter":9729,"minFilter":9987,"wrapS":33071,"wrapT":33071}],""")
                append(""""images":[{"bufferView":4,"mimeType":"image/jpeg"}],""")
                append(""""meshes":[{"name":"$meshNodeName","primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2},"indices":3,"material":0}]}],""")
            } else {
                append(""""materials":[{"name":"VertexColorMat","pbrMetallicRoughness":{"baseColorFactor":[1.0,1.0,1.0,1.0],"metallicFactor":0.0,"roughnessFactor":0.76},"doubleSided":true}],""")
                append(""""meshes":[{"name":"$meshNodeName","primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"COLOR_0":2},"indices":3,"material":0}]}],""")
            }
            append(""""accessors":[""")
            append(
                String.format(
                    Locale.US,
                    """{"bufferView":0,"componentType":5126,"count":%d,"type":"VEC3","min":[%.6f,%.6f,%.6f],"max":[%.6f,%.6f,%.6f]},""",
                    vCount, minX, minY, minZ, maxX, maxY, maxZ,
                )
            )
            append("""{"bufferView":1,"componentType":5126,"count":$vCount,"type":"VEC3"},""")
            if (hasTexture) {
                append("""{"bufferView":2,"componentType":5126,"count":$vCount,"type":"VEC2"},""")
            } else {
                append("""{"bufferView":2,"componentType":5126,"count":$vCount,"type":"VEC3"},""")
            }
            append("""{"bufferView":3,"componentType":5125,"count":$iCount,"type":"SCALAR"}""")
            append("""],"bufferViews":[""")
            append("""{"buffer":0,"byteOffset":$posOff,"byteLength":$posBytes,"target":34962},""")
            append("""{"buffer":0,"byteOffset":$normOff,"byteLength":$normBytes,"target":34962},""")
            append("""{"buffer":0,"byteOffset":$attr2Off,"byteLength":$attr2Bytes,"target":34962},""")
            append("""{"buffer":0,"byteOffset":$idxOff,"byteLength":$idxBytes,"target":34963}""")
            if (hasTexture) {
                append(""",{"buffer":0,"byteOffset":$texOff,"byteLength":${jpegBytes.size}}""")
            }
            append("""],"buffers":[{"byteLength":$binLength}]}""")
        }

        val jsonRaw = jsonStr.toByteArray(Charsets.UTF_8)
        val jsonPad = (4 - (jsonRaw.size % 4)) % 4
        val jsonChunkLen = jsonRaw.size + jsonPad
        val totalLen = 12 + 8 + jsonChunkLen + 8 + binLength

        val tag = if (ultraSubdiv) "Ultra" else if (hasTexture) "3DMM" else "360"
        val kind = if (!hasTexture) "Object3D" else if (mesh.fullHead) "Head" else "Face"
        val fileName = "MLCamera_${kind}_${tag}_${System.currentTimeMillis()}.glb"

        val savedUri = writeDownloadFile(context, fileName, "model/gltf-binary") { rawOut ->
            val out = BufferedOutputStream(rawOut, 65536)
            val hdr = ByteBuffer.allocate(20).order(ByteOrder.LITTLE_ENDIAN)
            hdr.putInt(0x46546C67) // "glTF"
            hdr.putInt(2)          // version 2
            hdr.putInt(totalLen)
            hdr.putInt(jsonChunkLen)
            hdr.putInt(0x4E4F534A) // "JSON"
            out.write(hdr.array())
            out.write(jsonRaw)
            repeat(jsonPad) { out.write(0x20) } // space padding for JSON chunk

            val binHdr = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN)
            binHdr.putInt(binLength)
            binHdr.putInt(0x004E4942) // "BIN\0"
            out.write(binHdr.array())

            // Stream binary views in 64KB chunks (low peak memory even for 165k vertices!)
            val scratch = ByteBuffer.allocate(65536).order(ByteOrder.LITTLE_ENDIAN)

            fun flushScratch() {
                if (scratch.position() > 0) {
                    out.write(scratch.array(), 0, scratch.position())
                    scratch.clear()
                }
            }

            // View 0: POSITION (VEC3 float32)
            for (i in 0 until vCount) {
                if (scratch.remaining() < 12) flushScratch()
                scratch.putFloat(g.vx[i]); scratch.putFloat(g.vy[i]); scratch.putFloat(g.vz[i])
            }
            flushScratch()

            // View 1: NORMAL (VEC3 float32)
            for (i in 0 until vCount) {
                if (scratch.remaining() < 12) flushScratch()
                scratch.putFloat(g.nx[i]); scratch.putFloat(g.ny[i]); scratch.putFloat(g.nz[i])
            }
            flushScratch()

            // View 2: TEXCOORD_0 (VEC2 float32) for textured faces OR COLOR_0 (VEC3 linear RGB) for 360° objects
            if (hasTexture) {
                for (i in 0 until vCount) {
                    if (scratch.remaining() < 8) flushScratch()
                    scratch.putFloat(g.vu[i]); scratch.putFloat(g.vv[i])
                }
            } else {
                for (i in 0 until vCount) {
                    if (scratch.remaining() < 12) flushScratch()
                    // glTF 2.0 COLOR_0 expects linear RGB (convert sRGB -> linear with gamma 2.2)
                    scratch.putFloat(g.vr[i].coerceIn(0f, 1f).pow(2.2f))
                    scratch.putFloat(g.vg[i].coerceIn(0f, 1f).pow(2.2f))
                    scratch.putFloat(g.vb[i].coerceIn(0f, 1f).pow(2.2f))
                }
            }
            flushScratch()

            // View 3: INDICES (SCALAR uint32)
            for (i in 0 until iCount) {
                if (scratch.remaining() < 4) flushScratch()
                scratch.putInt(g.tris[i])
            }
            flushScratch()

            // View 4: Embedded JPEG Texture
            if (hasTexture) {
                out.write(jpegBytes)
                repeat(texPad) { out.write(0) }
            }
            out.flush()
        }

        return ExportResult(
            fileName = fileName,
            uri = savedUri,
            vertexCount = vCount,
            triangleCount = iCount / 3,
            format = "glb",
        )
    }

    /**
     * Export textured Wavefront `.obj` + `.mtl` + `.jpg` with photo RGB vertex colors,
     * UV coordinates (`vt`), and smooth normals (`vn`) into Android Downloads.
     */
    fun exportTexturedObj(
        context: Context,
        mesh: DenseHead3DStore.DenseMesh,
        ultraSubdiv: Boolean,
    ): ExportResult {
        val g = prepareGeometry(mesh, ultraSubdiv)
        val vCount = g.vx.size
        val nTris = g.tris.size / 3
        val ts = System.currentTimeMillis()
        val tag = if (ultraSubdiv) "Ultra" else if (mesh.texture != null) "3DMM" else "360"
        val kind = if (mesh.texture == null) "Object3D" else if (mesh.fullHead) "Head" else "Face"
        val baseName = "MLCamera_${kind}_${tag}_$ts"
        val objName = "$baseName.obj"
        val mtlName = "$baseName.mtl"
        val texName = "${baseName}_tex.jpg"
        val companions = mutableListOf<String>()

        // 1. Write companion JPEG texture & .mtl if texture exists
        val hasTexture = mesh.texture != null
        if (mesh.texture != null) {
            writeDownloadFile(context, texName, "image/jpeg") { out ->
                mesh.texture.compress(Bitmap.CompressFormat.JPEG, 92, out)
            }
            companions.add(texName)

            val mtlText = buildString {
                append("# ML Camera 3DMM Material\n")
                append("newmtl PhotoHeadMat\n")
                append("Ka 0.15 0.15 0.15\n")
                append("Kd 1.00 1.00 1.00\n")
                append("Ks 0.12 0.12 0.12\n")
                append("Ns 32.0\n")
                append("d 1.0\n")
                append("illum 2\n")
                append("map_Kd $texName\n")
            }
            writeDownloadFile(context, mtlName, "text/plain") { out ->
                out.write(mtlText.toByteArray(Charsets.UTF_8))
            }
            companions.add(mtlName)
        }

        // 2. Stream .obj directly to OutputStream (avoids 30MB StringBuilder peak RAM for 165k Ultra!)
        val savedUri = writeDownloadFile(context, objName, "text/plain") { rawOut ->
            val out = BufferedOutputStream(rawOut, 65536)
            val sb = StringBuilder(32768)

            fun flushBuf() {
                if (sb.isNotEmpty()) {
                    out.write(sb.toString().toByteArray(Charsets.UTF_8))
                    sb.setLength(0)
                }
            }

            sb.append("# ML Camera 3DMM ${if (mesh.fullHead) "Full Head" else "Face"} ($tag, ${vCount}v, ${nTris}f, 3DDFA-V2)\n")
            if (hasTexture) sb.append("mtllib $mtlName\n")
            sb.append("o Head3DMM_$tag\n")
            if (hasTexture) sb.append("usemtl PhotoHeadMat\n")
            sb.append("s 1\n")

            // Vertices with per-vertex photo RGB colors
            for (i in 0 until vCount) {
                sb.append(
                    String.format(
                        Locale.US,
                        "v %.5f %.5f %.5f %.4f %.4f %.4f\n",
                        g.vx[i], g.vy[i], g.vz[i],
                        g.vr[i], g.vg[i], g.vb[i],
                    )
                )
                if (sb.length >= 28000) flushBuf()
            }

            // UV coordinates (OBJ V is bottom-up = 1 - glTF V)
            for (i in 0 until vCount) {
                sb.append(String.format(Locale.US, "vt %.5f %.5f\n", g.vu[i], 1f - g.vv[i]))
                if (sb.length >= 28000) flushBuf()
            }

            // Smooth normals
            for (i in 0 until vCount) {
                sb.append(String.format(Locale.US, "vn %.5f %.5f %.5f\n", g.nx[i], g.ny[i], g.nz[i]))
                if (sb.length >= 28000) flushBuf()
            }

            // Faces: f a/a/a b/b/b c/c/c
            for (ti in 0 until nTris) {
                val a = g.tris[ti * 3] + 1
                val b = g.tris[ti * 3 + 1] + 1
                val c = g.tris[ti * 3 + 2] + 1
                sb.append("f ")
                    .append(a).append('/').append(a).append('/').append(a).append(' ')
                    .append(b).append('/').append(b).append('/').append(b).append(' ')
                    .append(c).append('/').append(c).append('/').append(c).append('\n')
                if (sb.length >= 28000) flushBuf()
            }
            flushBuf()
            out.flush()
        }

        return ExportResult(
            fileName = objName,
            uri = savedUri,
            vertexCount = vCount,
            triangleCount = nTris,
            format = "obj",
            companionFiles = companions,
        )
    }

    private fun writeDownloadFile(
        context: Context,
        fileName: String,
        mimeType: String,
        writer: (OutputStream) -> Unit,
    ): String {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val values = ContentValues().apply {
                put(MediaStore.Downloads.DISPLAY_NAME, fileName)
                put(MediaStore.Downloads.MIME_TYPE, mimeType)
                put(MediaStore.Downloads.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS)
                put(MediaStore.Downloads.IS_PENDING, 1)
            }
            val resolver = context.contentResolver
            val itemUri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
                ?: throw IllegalStateException("MediaStore failed to create $fileName")
            resolver.openOutputStream(itemUri)?.use { writer(it) }
                ?: throw IllegalStateException("Cannot open output stream for $fileName")
            values.clear()
            values.put(MediaStore.Downloads.IS_PENDING, 0)
            resolver.update(itemUri, values, null, null)
            return itemUri.toString()
        } else {
            @Suppress("DEPRECATION")
            val dlDir = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
            dlDir.mkdirs()
            val outFile = File(dlDir, fileName)
            FileOutputStream(outFile).use { writer(it) }
            return "file://${outFile.absolutePath}"
        }
    }
}
