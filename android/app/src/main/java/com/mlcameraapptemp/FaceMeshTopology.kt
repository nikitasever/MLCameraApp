package com.mlcameraapptemp

import com.google.mediapipe.tasks.components.containers.Connection
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker

/**
 * Shared MediaPipe 478-point topology edges and reconstructed triangle faces.
 */
object FaceMeshTopology {

    private fun toEdgeArray(connections: Set<Connection>): IntArray {
        val arr = IntArray(connections.size * 2)
        var i = 0
        for (c in connections) {
            arr[i++] = c.start()
            arr[i++] = c.end()
        }
        return arr
    }

    val tesselationEdges: IntArray by lazy { toEdgeArray(FaceLandmarker.FACE_LANDMARKS_TESSELATION) }
    val leftEyeEdges: IntArray by lazy { toEdgeArray(FaceLandmarker.FACE_LANDMARKS_LEFT_EYE) }
    val rightEyeEdges: IntArray by lazy { toEdgeArray(FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE) }
    val leftBrowEdges: IntArray by lazy { toEdgeArray(FaceLandmarker.FACE_LANDMARKS_LEFT_EYE_BROW) }
    val rightBrowEdges: IntArray by lazy { toEdgeArray(FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE_BROW) }
    val leftIrisEdges: IntArray by lazy { toEdgeArray(FaceLandmarker.FACE_LANDMARKS_LEFT_IRIS) }
    val rightIrisEdges: IntArray by lazy { toEdgeArray(FaceLandmarker.FACE_LANDMARKS_RIGHT_IRIS) }
    val lipEdges: IntArray by lazy { toEdgeArray(FaceLandmarker.FACE_LANDMARKS_LIPS) }
    val ovalEdges: IntArray by lazy { toEdgeArray(FaceLandmarker.FACE_LANDMARKS_FACE_OVAL) }

    /**
     * Reconstruct canonical mesh triangles (a, b, c) directly from FACE_LANDMARKS_TESSELATION
     * undirected edge adjacency (every 3-clique forms a surface triangle).
     */
    val triangles: Array<IntArray> by lazy {
        val adj = HashMap<Int, HashSet<Int>>(512)
        for (c in FaceLandmarker.FACE_LANDMARKS_TESSELATION) {
            val u = c.start()
            val v = c.end()
            if (u == v) continue
            adj.getOrPut(u) { HashSet() }.add(v)
            adj.getOrPut(v) { HashSet() }.add(u)
        }
        val tris = ArrayList<IntArray>(1024)
        for ((a, neighborsA) in adj) {
            for (b in neighborsA) {
                if (b <= a) continue
                val neighborsB = adj[b] ?: continue
                for (c in neighborsA) {
                    if (c <= b) continue
                    if (c in neighborsB) {
                        tris.add(intArrayOf(a, b, c))
                    }
                }
            }
        }
        tris.toTypedArray()
    }
}
