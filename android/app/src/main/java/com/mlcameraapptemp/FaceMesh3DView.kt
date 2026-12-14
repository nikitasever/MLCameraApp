package com.mlcameraapptemp

import android.content.Context
import android.graphics.BitmapShader
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Shader
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.view.View
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Hardware-accelerated 60fps 3D Face & Full Head Mesh renderer:
 * - mode="overlay": full 478-point triangulated AR wireframe + upper forehead/hairline extension
 * - mode="interactive3d": 360-degree rotatable HD 3D Head/Face Model with:
 *   - cached Loop-subdivided mesh (Std ~2.2k / HD ~8.8k tris)
 *   - real Photo RGB vertex-color 3D shading ("photo"), Sculpted Depth ("depth"),
 *     Wireframe ("wireframe"), and Point Cloud ("points")
 *   - back-face culling for crisp solid shading & fast 60fps finger drag + pinch zoom
 */
class FaceMesh3DView(context: Context) : View(context) {

    private var landmarks: FloatArray = FloatArray(0)
    private var vertexColors: FloatArray? = null
    private var hairColor: FloatArray? = null
    private var mode: String = "overlay"       // "overlay" | "interactive3d"
    private var fitMode: String = "cover"      // "cover" | "contain"
    private var renderStyle: String = "photo"  // "photo" | "depth" | "wireframe" | "points"
    private var mirror: Boolean = false
    private var fullHead: Boolean = true
    private var depthScale: Float = 1.0f
    private var subdivLevels: Int = 1          // 0=Std, 1=HD (viewer caps at 1 for smooth 60fps)
    private var frameWidth: Float = 720f
    private var frameHeight: Float = 1280f
    private var autoRotate: Boolean = false
    private var denseMeshId: String? = null

    private var cachedMesh: FullHead3DBuilder.MeshData? = null
    private var meshDirty: Boolean = true
    private var cachedShaderMeshId: String? = null
    private var cachedBitmapShader: BitmapShader? = null
    private val denseTriPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val denseWirePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(110, 0, 240, 255)
        strokeWidth = 0.85f
        style = Paint.Style.STROKE
    }
    private val densePointPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        strokeWidth = 2.0f
        strokeCap = Paint.Cap.ROUND
    }
    // Lazy-allocated reusable GPU drawVertices batch buffers (zero per-frame GC)
    private val batchTris = 8192
    private var batchVerts: FloatArray? = null
    private var batchTexs: FloatArray? = null
    private var batchColors: IntArray? = null

    // Interactive 3D camera controls
    private var yawDeg: Float = 20f
    private var pitchDeg: Float = -5f
    private var zoom: Float = 1.0f
    private var lastTouchX: Float = 0f
    private var lastTouchY: Float = 0f
    private var isDragging: Boolean = false
    private var lastTapMs: Long = 0L

    private val scaleDetector = ScaleGestureDetector(
        context,
        object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
            override fun onScale(detector: ScaleGestureDetector): Boolean {
                zoom = (zoom * detector.scaleFactor).coerceIn(0.55f, 2.8f)
                invalidate()
                return true
            }
        }
    )

    private val tessPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(115, 0, 240, 255)
        strokeWidth = 1.15f
        style = Paint.Style.STROKE
    }
    private val shellWirePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(90, 110, 145, 255)
        strokeWidth = 1.2f
        style = Paint.Style.STROKE
    }
    private val foreheadCrownPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(185, 0, 240, 255)
        strokeWidth = 2.0f
        style = Paint.Style.STROKE
    }
    private val ovalPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(215, 255, 107, 157)
        strokeWidth = 2.1f
        style = Paint.Style.STROKE
    }
    private val eyePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(235, 0, 255, 136)
        strokeWidth = 2.3f
        style = Paint.Style.STROKE
    }
    private val browPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(220, 0, 191, 255)
        strokeWidth = 2.3f
        style = Paint.Style.STROKE
    }
    private val irisPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(255, 0, 240, 255)
        strokeWidth = 2.5f
        style = Paint.Style.STROKE
    }
    private val lipPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(230, 255, 215, 0)
        strokeWidth = 2.3f
        style = Paint.Style.STROKE
    }
    private val pupilDotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        style = Paint.Style.FILL
    }
    private val triFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val triWirePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(52, 0, 240, 255)
        strokeWidth = 0.7f
        style = Paint.Style.STROKE
    }
    private val shellTriWirePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(35, 120, 155, 255)
        strokeWidth = 0.65f
        style = Paint.Style.STROKE
    }
    private val pointPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val triPath = Path()
    private val spinRunnable = object : Runnable {
        override fun run() {
            if (autoRotate && mode == "interactive3d" && !isDragging && isAttachedToWindow) {
                yawDeg = (yawDeg + 0.85f) % 360f
                invalidate()
                postOnAnimation(this)
            }
        }
    }

    fun setLandmarks(values: FloatArray) {
        landmarks = values
        meshDirty = true
        invalidate()
    }

    fun setVertexColors(values: FloatArray?) {
        vertexColors = values
        meshDirty = true
        invalidate()
    }

    fun setHairColor(values: FloatArray?) {
        hairColor = values
        meshDirty = true
        invalidate()
    }

    fun setMode(m: String) {
        mode = m
        updateSpin()
        invalidate()
    }

    fun setFitMode(f: String) {
        fitMode = f
        invalidate()
    }

    fun setRenderStyle(s: String) {
        renderStyle = s
        invalidate()
    }

    fun setMirror(m: Boolean) {
        mirror = m
        invalidate()
    }

    fun setFullHead(enabled: Boolean) {
        if (fullHead != enabled) {
            fullHead = enabled
            meshDirty = true
            invalidate()
        }
    }

    fun setDepthScale(scale: Float) {
        if (abs(depthScale - scale) > 0.005f) {
            depthScale = scale
            meshDirty = true
            invalidate()
        }
    }

    fun setSubdivLevels(levels: Int) {
        val capped = levels.coerceIn(0, 1) // interactive viewer caps at HD (1x Loop ~8.8k tris) for 60fps
        if (subdivLevels != capped) {
            subdivLevels = capped
            meshDirty = true
            invalidate()
        }
    }

    fun setFrameWidth(w: Float) {
        if (w > 0f && abs(frameWidth - w) > 0.5f) {
            frameWidth = w
            meshDirty = true
            invalidate()
        }
    }

    fun setFrameHeight(h: Float) {
        if (h > 0f && abs(frameHeight - h) > 0.5f) {
            frameHeight = h
            meshDirty = true
            invalidate()
        }
    }

    fun setAutoRotate(enabled: Boolean) {
        autoRotate = enabled
        updateSpin()
    }

    fun setDenseMeshId(meshId: String?) {
        if (denseMeshId != meshId) {
            denseMeshId = meshId
            cachedShaderMeshId = null
            cachedBitmapShader = null
            invalidate()
        }
    }

    private fun updateSpin() {
        removeCallbacks(spinRunnable)
        if (autoRotate && mode == "interactive3d" && isAttachedToWindow) {
            postOnAnimation(spinRunnable)
        }
    }

    override fun onAttachedToWindow() {
        super.onAttachedToWindow()
        updateSpin()
    }

    override fun onDetachedFromWindow() {
        removeCallbacks(spinRunnable)
        super.onDetachedFromWindow()
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (mode != "interactive3d") return false
        scaleDetector.onTouchEvent(event)

        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                parent?.requestDisallowInterceptTouchEvent(true)
                val now = System.currentTimeMillis()
                if (now - lastTapMs < 280L) {
                    yawDeg = 0f
                    pitchDeg = 0f
                    zoom = 1.0f
                    invalidate()
                }
                lastTapMs = now
                lastTouchX = event.x
                lastTouchY = event.y
                isDragging = true
            }
            MotionEvent.ACTION_MOVE -> {
                if (!scaleDetector.isInProgress && isDragging && event.pointerCount == 1) {
                    val dx = event.x - lastTouchX
                    val dy = event.y - lastTouchY
                    yawDeg += dx * 0.45f
                    pitchDeg = (pitchDeg + dy * 0.35f).coerceIn(-75f, 75f)
                    lastTouchX = event.x
                    lastTouchY = event.y
                    invalidate()
                }
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                isDragging = false
                parent?.requestDisallowInterceptTouchEvent(false)
                updateSpin()
            }
        }
        return true
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (width <= 0 || height <= 0) return

        if (mode == "interactive3d") {
            val dense = DenseHead3DStore.get(denseMeshId)
            if (dense != null) {
                drawDense3DMM(canvas, dense)
                return
            }
            val count = landmarks.size / 3
            if (count >= 468) drawInteractive3D(canvas)
        } else {
            val count = landmarks.size / 3
            if (count >= 468) drawArOverlay(canvas, count)
        }
    }

    private fun drawEdgeSet(canvas: Canvas, edges: IntArray, px: FloatArray, py: FloatArray, count: Int, paint: Paint) {
        val segs = FloatArray(edges.size * 2)
        var n = 0
        var i = 0
        while (i + 1 < edges.size) {
            val a = edges[i]; val b = edges[i + 1]
            if (a < count && b < count) {
                segs[n++] = px[a]; segs[n++] = py[a]
                segs[n++] = px[b]; segs[n++] = py[b]
            }
            i += 2
        }
        if (n > 0) canvas.drawLines(segs, 0, n, paint)
    }

    private fun drawArOverlay(canvas: Canvas, count: Int) {
        val vw = width.toFloat()
        val vh = height.toFloat()
        val scale = if (fitMode == "contain") {
            min(vw / frameWidth, vh / frameHeight)
        } else {
            max(vw / frameWidth, vh / frameHeight)
        }
        val offsetX = (vw - frameWidth * scale) / 2f
        val offsetY = (vh - frameHeight * scale) / 2f

        val px = FloatArray(count)
        val py = FloatArray(count)
        for (i in 0 until count) {
            val nx = if (mirror) 1f - landmarks[i * 3] else landmarks[i * 3]
            val ny = landmarks[i * 3 + 1]
            px[i] = nx * frameWidth * scale + offsetX
            py[i] = ny * frameHeight * scale + offsetY
        }

        drawForeheadExtensionOverlay(canvas, px, py)

        drawEdgeSet(canvas, FaceMeshTopology.tesselationEdges, px, py, count, tessPaint)
        drawEdgeSet(canvas, FaceMeshTopology.ovalEdges, px, py, count, ovalPaint)
        drawEdgeSet(canvas, FaceMeshTopology.leftBrowEdges, px, py, count, browPaint)
        drawEdgeSet(canvas, FaceMeshTopology.rightBrowEdges, px, py, count, browPaint)
        drawEdgeSet(canvas, FaceMeshTopology.leftEyeEdges, px, py, count, eyePaint)
        drawEdgeSet(canvas, FaceMeshTopology.rightEyeEdges, px, py, count, eyePaint)
        drawEdgeSet(canvas, FaceMeshTopology.lipEdges, px, py, count, lipPaint)
        drawEdgeSet(canvas, FaceMeshTopology.leftIrisEdges, px, py, count, irisPaint)
        drawEdgeSet(canvas, FaceMeshTopology.rightIrisEdges, px, py, count, irisPaint)

        if (count >= 478) {
            canvas.drawCircle(px[468], py[468], 3.5f, pupilDotPaint)
            canvas.drawCircle(px[473], py[473], 3.5f, pupilDotPaint)
        }
    }

    private fun drawForeheadExtensionOverlay(canvas: Canvas, px: FloatArray, py: FloatArray) {
        val oval = FullHead3DBuilder.orderedOval
        val n = oval.size
        if (n < 16) return

        val midX = (px[234] + px[454]) * 0.5f
        val midY = (py[10] + py[152]) * 0.5f
        var upX = px[10] - px[152]
        var upY = py[10] - py[152]
        val faceH = sqrt(upX * upX + upY * upY).coerceAtLeast(10f)
        upX /= faceH; upY /= faceH
        val rightX = -upY
        val rightY = upX

        val ring1X = FloatArray(n); val ring1Y = FloatArray(n)
        val ring2X = FloatArray(n); val ring2Y = FloatArray(n)
        val isUpper = BooleanArray(n)

        for (k in 0 until n) {
            val idx = oval[k]
            val dx = px[idx] - midX
            val dy = py[idx] - midY
            val localR = dx * rightX + dy * rightY
            val localU = dx * upX + dy * upY
            val theta = atan2(localR, localU)
            val topW = max(0f, cos(theta)).pow(1.25f)
            isUpper[k] = cos(theta) > -0.15f

            ring1X[k] = midX + rightX * (localR * 1.04f) + upX * (localU + topW * 0.17f * faceH)
            ring1Y[k] = midY + rightY * (localR * 1.04f) + upY * (localU + topW * 0.17f * faceH)
            ring2X[k] = midX + rightX * (localR * 1.06f) + upX * (localU + topW * 0.34f * faceH)
            ring2Y[k] = midY + rightY * (localR * 1.06f) + upY * (localU + topW * 0.34f * faceH)
        }

        for (k in 0 until n) {
            val kn = (k + 1) % n
            if (!isUpper[k] || !isUpper[kn]) continue
            val a = oval[k]
            canvas.drawLine(px[a], py[a], ring1X[k], ring1Y[k], shellWirePaint)
            canvas.drawLine(ring1X[k], ring1Y[k], ring1X[kn], ring1Y[kn], shellWirePaint)
            canvas.drawLine(px[a], py[a], ring1X[kn], ring1Y[kn], shellWirePaint)
            canvas.drawLine(ring1X[k], ring1Y[k], ring2X[k], ring2Y[k], shellWirePaint)
            canvas.drawLine(ring2X[k], ring2Y[k], ring2X[kn], ring2Y[kn], foreheadCrownPaint)
        }
    }

    private fun getOrBuildMesh(): FullHead3DBuilder.MeshData {
        val existing = cachedMesh
        if (!meshDirty && existing != null) return existing
        val aspect = frameHeight / frameWidth
        val built = FullHead3DBuilder.buildCenteredMesh(
            landmarks = landmarks,
            aspectHeightOverWidth = aspect,
            includeFullHead = fullHead,
            vertexColors = vertexColors,
            hairColor = hairColor,
            depthScale = depthScale,
            subdivLevels = subdivLevels,
        )
        cachedMesh = built
        meshDirty = false
        return built
    }

    private fun drawInteractive3D(canvas: Canvas) {
        val vw = width.toFloat()
        val vh = height.toFloat()
        val cxScreen = vw / 2f
        val cyScreen = vh / 2f

        val mesh = getOrBuildMesh()
        val count = mesh.vx.size
        val faceCount = mesh.faceVertexCount

        val yawRad = Math.toRadians(yawDeg.toDouble()).toFloat()
        val pitchRad = Math.toRadians(pitchDeg.toDouble()).toFloat()
        val cosY = cos(yawRad); val sinY = sin(yawRad)
        val cosP = cos(pitchRad); val sinP = sin(pitchRad)

        val camDist = 3.3f
        val focal = min(vw, vh) * 0.43f * zoom

        val rx = FloatArray(count)
        val ry = FloatArray(count)
        val rz = FloatArray(count)
        val sx = FloatArray(count)
        val sy = FloatArray(count)
        var minZ = Float.MAX_VALUE
        var maxZ = -Float.MAX_VALUE

        for (i in 0 until count) {
            val x1 = mesh.vx[i] * cosY + mesh.vz[i] * sinY
            val z1 = -mesh.vx[i] * sinY + mesh.vz[i] * cosY
            val y1 = mesh.vy[i]

            val y2 = y1 * cosP - z1 * sinP
            val z2 = y1 * sinP + z1 * cosP
            val x2 = x1

            rx[i] = x2; ry[i] = y2; rz[i] = z2
            if (z2 < minZ) minZ = z2
            if (z2 > maxZ) maxZ = z2

            val persp = focal / (camDist - z2).coerceAtLeast(0.5f)
            sx[i] = cxScreen + x2 * persp
            sy[i] = cyScreen + y2 * persp
        }

        val zRange = max(0.01f, maxZ - minZ)

        when (renderStyle) {
            "points" -> {
                for (i in 0 until count) {
                    val depthT = ((rz[i] - minZ) / zRange).coerceIn(0f, 1f)
                    val isIris = i in 468..477 && i < faceCount
                    pointPaint.color = when {
                        isIris -> Color.CYAN
                        mesh.isFaceVertex[i] -> depthColor(depthT, 240)
                        else -> Color.argb(170, 95, 130, 240)
                    }
                    val radius = if (isIris) 4.0f else if (subdivLevels > 0) (1.1f + depthT * 1.2f) else (1.7f + depthT * 1.9f)
                    canvas.drawCircle(sx[i], sy[i], radius, pointPaint)
                }
            }
            "wireframe" -> {
                val tris = mesh.triangles
                val faceSegs = FloatArray(tris.size * 12)
                val shellSegs = FloatArray(tris.size * 12)
                var fn = 0; var sn = 0
                for (t in tris) {
                    val a = t[0]; val b = t[1]; val c = t[2]
                    if (a >= count || b >= count || c >= count) continue
                    // Back-face cull wireframe on full head for clean readability
                    if (fullHead) {
                        val ux = rx[b] - rx[a]; val uy = ry[b] - ry[a]
                        val wx = rx[c] - rx[a]; val wy = ry[c] - ry[a]
                        val crossZ = ux * wy - uy * wx
                        if (crossZ < -0.0005f) continue
                    }
                    val isFaceTri = mesh.isFaceVertex[a] && mesh.isFaceVertex[b] && mesh.isFaceVertex[c]
                    if (isFaceTri) {
                        faceSegs[fn++] = sx[a]; faceSegs[fn++] = sy[a]; faceSegs[fn++] = sx[b]; faceSegs[fn++] = sy[b]
                        faceSegs[fn++] = sx[b]; faceSegs[fn++] = sy[b]; faceSegs[fn++] = sx[c]; faceSegs[fn++] = sy[c]
                        faceSegs[fn++] = sx[c]; faceSegs[fn++] = sy[c]; faceSegs[fn++] = sx[a]; faceSegs[fn++] = sy[a]
                    } else {
                        shellSegs[sn++] = sx[a]; shellSegs[sn++] = sy[a]; shellSegs[sn++] = sx[b]; shellSegs[sn++] = sy[b]
                        shellSegs[sn++] = sx[b]; shellSegs[sn++] = sy[b]; shellSegs[sn++] = sx[c]; shellSegs[sn++] = sy[c]
                    }
                }
                if (sn > 0) canvas.drawLines(shellSegs, 0, sn, shellWirePaint)
                if (fn > 0) canvas.drawLines(faceSegs, 0, fn, tessPaint)
                if (rz[1] > -0.15f) {
                    drawEdgeSet(canvas, FaceMeshTopology.leftEyeEdges, sx, sy, faceCount, eyePaint)
                    drawEdgeSet(canvas, FaceMeshTopology.rightEyeEdges, sx, sy, faceCount, eyePaint)
                    drawEdgeSet(canvas, FaceMeshTopology.leftIrisEdges, sx, sy, faceCount, irisPaint)
                    drawEdgeSet(canvas, FaceMeshTopology.rightIrisEdges, sx, sy, faceCount, irisPaint)
                    drawEdgeSet(canvas, FaceMeshTopology.lipEdges, sx, sy, faceCount, lipPaint)
                }
            }
            else -> {
                val isPhoto = renderStyle == "photo"
                val tris = mesh.triangles
                // Compact primitive index + Z arrays to avoid boxing overhead on 8k+ triangles
                val visIdx = IntArray(tris.size)
                val visZ = FloatArray(tris.size)
                val visNdotL = FloatArray(tris.size)
                var visCount = 0

                val lx = 0.25f; val ly = -0.32f; val lz = 0.91f

                for (idx in tris.indices) {
                    val t = tris[idx]
                    val a = t[0]; val b = t[1]; val c = t[2]
                    if (a >= count || b >= count || c >= count) continue

                    val ux = rx[b] - rx[a]; val uy = ry[b] - ry[a]; val uz = rz[b] - rz[a]
                    val wx = rx[c] - rx[a]; val wy = ry[c] - ry[a]; val wz = rz[c] - rz[a]
                    var nx = uy * wz - uz * wy
                    var ny = uz * wx - ux * wz
                    var nz = ux * wy - uy * wx

                    // Back-face cull on closed full-head mesh (doubles speed & eliminates z-fighting)
                    if (fullHead && nz < -0.0002f) continue

                    val nLen = sqrt(nx * nx + ny * ny + nz * nz).coerceAtLeast(1e-5f)
                    nx /= nLen; ny /= nLen; nz /= nLen

                    val ndotl = if (fullHead) {
                        (nx * lx + ny * ly + nz * lz).coerceIn(0.24f, 1.0f)
                    } else {
                        abs(nx * lx + ny * ly + nz * lz).coerceIn(0.24f, 1.0f)
                    }

                    visIdx[visCount] = idx
                    visZ[visCount] = (rz[a] + rz[b] + rz[c]) * 0.3333f
                    visNdotL[visCount] = ndotl
                    visCount++
                }

                // Sort visible triangles back-to-front by Z
                val order = Array(visCount) { it }
                order.sortWith { i1, i2 -> visZ[i1].compareTo(visZ[i2]) }

                for (k in order) {
                    val t = tris[visIdx[k]]
                    val a = t[0]; val b = t[1]; val c = t[2]
                    val ndotl = visNdotL[k]
                    val avgZ = visZ[k]
                    val isFaceTri = mesh.isFaceVertex[a] && mesh.isFaceVertex[b] && mesh.isFaceVertex[c]

                    if (isPhoto) {
                        val cr = (mesh.vr[a] + mesh.vr[b] + mesh.vr[c]) * 0.3333f
                        val cg = (mesh.vg[a] + mesh.vg[b] + mesh.vg[c]) * 0.3333f
                        val cb = (mesh.vb[a] + mesh.vb[b] + mesh.vb[c]) * 0.3333f
                        // Soft ambient + diffuse lighting so real skin/eyes/lips look natural & 3D
                        val lit = 0.42f + 0.68f * ndotl
                        val r = (cr * 255f * lit).toInt().coerceIn(0, 255)
                        val g = (cg * 255f * lit).toInt().coerceIn(0, 255)
                        val bl = (cb * 255f * lit).toInt().coerceIn(0, 255)
                        triFillPaint.color = Color.argb(255, r, g, bl)
                    } else {
                        val depthT = ((avgZ - minZ) / zRange).coerceIn(0f, 1f)
                        if (isFaceTri) {
                            val r = ((20 + depthT * 28) * ndotl).toInt().coerceIn(0, 255)
                            val g = ((108 + depthT * 142) * ndotl).toInt().coerceIn(0, 255)
                            val bl = ((175 + depthT * 80) * ndotl).toInt().coerceIn(0, 255)
                            triFillPaint.color = Color.argb(248, r, g, bl)
                        } else {
                            val r = ((30 + depthT * 36) * ndotl).toInt().coerceIn(0, 255)
                            val g = ((50 + depthT * 74) * ndotl).toInt().coerceIn(0, 255)
                            val bl = ((122 + depthT * 92) * ndotl).toInt().coerceIn(0, 255)
                            triFillPaint.color = Color.argb(245, r, g, bl)
                        }
                    }

                    triPath.reset()
                    triPath.moveTo(sx[a], sy[a])
                    triPath.lineTo(sx[b], sy[b])
                    triPath.lineTo(sx[c], sy[c])
                    triPath.close()
                    canvas.drawPath(triPath, triFillPaint)
                    if (!isPhoto) {
                        canvas.drawPath(triPath, if (isFaceTri) triWirePaint else shellTriWirePaint)
                    }
                }

                // Overlay crisp eye/lip lines only in non-photo depth mode when facing forward
                if (!isPhoto && rz[1] > -0.15f) {
                    drawEdgeSet(canvas, FaceMeshTopology.leftEyeEdges, sx, sy, faceCount, eyePaint)
                    drawEdgeSet(canvas, FaceMeshTopology.rightEyeEdges, sx, sy, faceCount, eyePaint)
                    drawEdgeSet(canvas, FaceMeshTopology.leftIrisEdges, sx, sy, faceCount, irisPaint)
                    drawEdgeSet(canvas, FaceMeshTopology.rightIrisEdges, sx, sy, faceCount, irisPaint)
                    drawEdgeSet(canvas, FaceMeshTopology.lipEdges, sx, sy, faceCount, lipPaint)
                }
            }
        }
    }

    /**
     * Hardware-accelerated 60fps renderer for full 41k-vertex / 82k-triangle 3DDFA-V2 3DMM meshes
     * using GPU Canvas.drawVertices() + BitmapShader UV Photo Texture + O(N) 256-bucket depth sort.
     */
    private fun drawDense3DMM(canvas: Canvas, mesh: DenseHead3DStore.DenseMesh) {
        val vw = width.toFloat()
        val vh = height.toFloat()
        val cxScreen = vw * 0.5f
        val cyScreen = vh * 0.5f

        val count = mesh.vx.size
        val yawRad = Math.toRadians(yawDeg.toDouble()).toFloat()
        val pitchRad = Math.toRadians(pitchDeg.toDouble()).toFloat()
        val cosY = cos(yawRad); val sinY = sin(yawRad)
        val cosP = cos(pitchRad); val sinP = sin(pitchRad)

        val camDist = 3.5f
        val focal = min(vw, vh) * 0.78f * zoom

        val rx = FloatArray(count)
        val ry = FloatArray(count)
        val rz = FloatArray(count)
        val sx = FloatArray(count)
        val sy = FloatArray(count)
        var minZ = Float.POSITIVE_INFINITY
        var maxZ = Float.NEGATIVE_INFINITY

        // DenseMesh is right-handed Y-up (+Z forward); screen flips Y (cy - y2 * persp)
        val mvx = mesh.vx; val mvy = mesh.vy; val mvz = mesh.vz
        for (i in 0 until count) {
            val x1 = mvx[i] * cosY + mvz[i] * sinY
            val z1 = -mvx[i] * sinY + mvz[i] * cosY
            val y1 = mvy[i]

            val y2 = y1 * cosP - z1 * sinP
            val z2 = y1 * sinP + z1 * cosP

            rx[i] = x1; ry[i] = y2; rz[i] = z2
            if (z2 < minZ) minZ = z2
            if (z2 > maxZ) maxZ = z2

            val persp = focal / (camDist - z2).coerceAtLeast(0.6f)
            sx[i] = cxScreen + x1 * persp
            sy[i] = cyScreen - y2 * persp
        }
        val zRange = max(0.01f, maxZ - minZ)

        if (renderStyle == "points") {
            val step = if (isDragging) 3 else 2
            val facePts = FloatArray((count / step + 4) * 2)
            val shellPts = FloatArray((count / step + 4) * 2)
            var fp = 0; var sp = 0
            val zCut = minZ + zRange * 0.30f
            var i = 0
            while (i < count) {
                if (rz[i] >= zCut) {
                    if (mesh.isFaceVertex[i]) {
                        facePts[fp++] = sx[i]; facePts[fp++] = sy[i]
                    } else {
                        shellPts[sp++] = sx[i]; shellPts[sp++] = sy[i]
                    }
                }
                i += step
            }
            densePointPaint.color = Color.argb(180, 110, 150, 255)
            if (sp > 0) canvas.drawPoints(shellPts, 0, sp, densePointPaint)
            densePointPaint.color = Color.argb(235, 0, 240, 255)
            if (fp > 0) canvas.drawPoints(facePts, 0, fp, densePointPaint)
            return
        }

        // Inverse-rotate studio key light into mesh-local space for ultra-fast smooth Gouraud per-vertex lighting
        val lx = 0.28f; val ly = 0.36f; val lz = 0.89f
        val ly1 = ly * cosP + lz * sinP
        val lz1 = -ly * sinP + lz * cosP
        val llx = lx * cosY - lz1 * sinY
        val lly = ly1
        val llz = lx * sinY + lz1 * cosY

        val vColor = IntArray(count)
        val usePhotoTex = renderStyle == "photo" && mesh.texture != null
        val useVertexColor = renderStyle == "photo" && mesh.texture == null
        val isWire = renderStyle == "wireframe"
        val isFace = mesh.isFaceVertex
        val mvnx = mesh.vnx; val mvny = mesh.vny; val mvnz = mesh.vnz
        val mvr = mesh.vr; val mvg = mesh.vg; val mvb = mesh.vb
        val cullBack = mesh.fullHead

        for (i in 0 until count) {
            val rawDot = mvnx[i] * llx + mvny[i] * lly + mvnz[i] * llz
            val ndotl = if (cullBack) rawDot.coerceIn(0.18f, 1.0f) else abs(rawDot).coerceIn(0.18f, 1.0f)
            vColor[i] = when {
                usePhotoTex -> {
                    val shade = (255f * (0.54f + 0.50f * ndotl)).toInt().coerceIn(0, 255)
                    Color.rgb(shade, shade, shade)
                }
                useVertexColor -> {
                    // Full-color 360° volumetric object rendered with smooth Gouraud lighting
                    val lit = 0.50f + 0.56f * ndotl
                    val r = (mvr[i] * 255f * lit).toInt().coerceIn(0, 255)
                    val g = (mvg[i] * 255f * lit).toInt().coerceIn(0, 255)
                    val b = (mvb[i] * 255f * lit).toInt().coerceIn(0, 255)
                    Color.rgb(r, g, b)
                }
                isWire -> {
                    val v = (14 + 26 * ndotl).toInt().coerceIn(0, 255)
                    Color.rgb(v / 2, v, (v * 1.4f).toInt().coerceAtMost(255))
                }
                else -> {
                    val depthT = ((rz[i] - minZ) / zRange).coerceIn(0f, 1f)
                    val spec = ndotl.pow(10f) * 52f
                    if (isFace[i]) {
                        val r = ((28f + depthT * 38f) * ndotl + spec).toInt().coerceIn(0, 255)
                        val g = ((128f + depthT * 118f) * ndotl + spec).toInt().coerceIn(0, 255)
                        val bl = ((188f + depthT * 65f) * ndotl + spec).toInt().coerceIn(0, 255)
                        Color.rgb(r, g, bl)
                    } else {
                        val r = ((32f + depthT * 32f) * ndotl + spec * 0.45f).toInt().coerceIn(0, 255)
                        val g = ((56f + depthT * 68f) * ndotl + spec * 0.45f).toInt().coerceIn(0, 255)
                        val bl = ((132f + depthT * 88f) * ndotl + spec * 0.45f).toInt().coerceIn(0, 255)
                        Color.rgb(r, g, bl)
                    }
                }
            }
        }

        val tris = mesh.triangles
        val nTris = tris.size / 3
        val visTri = IntArray(nTris)
        val visBucket = IntArray(nTris)
        val bucketCounts = IntArray(256)
        var visCount = 0

        for (ti in 0 until nTris) {
            val base = ti * 3
            val a = tris[base]; val b = tris[base + 1]; val c = tris[base + 2]
            if (cullBack) {
                val ux = rx[b] - rx[a]; val uy = ry[b] - ry[a]
                val wx = rx[c] - rx[a]; val wy = ry[c] - ry[a]
                if (ux * wy - uy * wx < -0.00005f) continue
            }

            val az = (rz[a] + rz[b] + rz[c]) * 0.3333f
            val bkt = (((az - minZ) / zRange) * 255f).toInt().coerceIn(0, 255)
            bucketCounts[bkt]++

            visTri[visCount] = ti
            visBucket[visCount] = bkt
            visCount++
        }

        if (visCount == 0) return

        // O(N) counting sort back-to-front (bucket 0 = farthest, bucket 255 = closest)
        val bucketOffsets = IntArray(256)
        var acc = 0
        for (b in 0 until 256) {
            bucketOffsets[b] = acc
            acc += bucketCounts[b]
        }
        val sortedIdx = IntArray(visCount)
        for (k in 0 until visCount) {
            val bkt = visBucket[k]
            sortedIdx[bucketOffsets[bkt]++] = k
        }

        // Allocate reusable GPU batch arrays once
        val vBuf = batchVerts ?: FloatArray(batchTris * 6).also { batchVerts = it }
        val tBuf = batchTexs ?: FloatArray(batchTris * 6).also { batchTexs = it }
        val cBuf = batchColors ?: IntArray(batchTris * 3).also { batchColors = it }

        if (usePhotoTex) {
            val tex = mesh.texture!!
            if (cachedShaderMeshId != mesh.id || cachedBitmapShader == null) {
                cachedBitmapShader = BitmapShader(tex, Shader.TileMode.CLAMP, Shader.TileMode.CLAMP)
                cachedShaderMeshId = mesh.id
            }
            denseTriPaint.shader = cachedBitmapShader
        } else {
            denseTriPaint.shader = null
        }

        val texW = mesh.texture?.width?.toFloat() ?: 1f
        val texH = mesh.texture?.height?.toFloat() ?: 1f
        val mvu = mesh.vu; val mvv = mesh.vv

        var bTris = 0
        fun flushBatch() {
            if (bTris == 0) return
            canvas.drawVertices(
                Canvas.VertexMode.TRIANGLES,
                bTris * 6,
                vBuf,
                0,
                if (usePhotoTex) tBuf else null,
                0,
                cBuf,
                0,
                null,
                0,
                0,
                denseTriPaint,
            )
            bTris = 0
        }

        for (sIdx in 0 until visCount) {
            val ti = visTri[sortedIdx[sIdx]]
            val base = ti * 3
            val a = tris[base]; val b = tris[base + 1]; val c = tris[base + 2]

            val vp = bTris * 6
            vBuf[vp] = sx[a]; vBuf[vp + 1] = sy[a]
            vBuf[vp + 2] = sx[b]; vBuf[vp + 3] = sy[b]
            vBuf[vp + 4] = sx[c]; vBuf[vp + 5] = sy[c]

            if (usePhotoTex) {
                tBuf[vp] = mvu[a] * texW; tBuf[vp + 1] = mvv[a] * texH
                tBuf[vp + 2] = mvu[b] * texW; tBuf[vp + 3] = mvv[b] * texH
                tBuf[vp + 4] = mvu[c] * texW; tBuf[vp + 5] = mvv[c] * texH
            }

            // Smooth per-vertex Gouraud shading (zero polygon/ring banding!)
            val cp = bTris * 3
            cBuf[cp] = vColor[a]; cBuf[cp + 1] = vColor[b]; cBuf[cp + 2] = vColor[c]
            bTris++
            if (bTris >= batchTris) flushBatch()
        }
        flushBatch()

        // Overlay crisp wireframe mesh lines on top of dark occlusion silhouette in wireframe mode
        if (isWire) {
            val wireSegs = FloatArray(min(visCount, 24000) * 8)
            var wn = 0
            val stride = if (visCount > 24000) 3 else 2
            var sIdx = 0
            while (sIdx < visCount && wn + 8 <= wireSegs.size) {
                val ti = visTri[sortedIdx[sIdx]]
                val base = ti * 3
                val a = tris[base]; val b = tris[base + 1]; val c = tris[base + 2]
                wireSegs[wn++] = sx[a]; wireSegs[wn++] = sy[a]; wireSegs[wn++] = sx[b]; wireSegs[wn++] = sy[b]
                wireSegs[wn++] = sx[b]; wireSegs[wn++] = sy[b]; wireSegs[wn++] = sx[c]; wireSegs[wn++] = sy[c]
                sIdx += stride
            }
            if (wn > 0) canvas.drawLines(wireSegs, 0, wn, denseWirePaint)
        }
    }

    private fun depthColor(t: Float, alpha: Int): Int {
        val r = ((1f - t) * 140f).toInt().coerceIn(0, 255)
        val g = (110f + t * 145f).toInt().coerceIn(0, 255)
        val b = (255f - t * 90f).toInt().coerceIn(0, 255)
        return Color.argb(alpha, r, g, b)
    }
}
