package com.mlcameraapptemp

import com.facebook.react.bridge.ReadableArray
import com.facebook.react.uimanager.SimpleViewManager
import com.facebook.react.uimanager.ThemedReactContext
import com.facebook.react.uimanager.annotations.ReactProp

class FaceMesh3DViewManager : SimpleViewManager<FaceMesh3DView>() {

    override fun getName() = "MLFaceMesh3DView"

    override fun createViewInstance(reactContext: ThemedReactContext): FaceMesh3DView =
        FaceMesh3DView(reactContext)

    @ReactProp(name = "landmarks")
    fun setLandmarks(view: FaceMesh3DView, arr: ReadableArray?) {
        if (arr == null || arr.size() == 0) {
            view.setLandmarks(FloatArray(0))
            return
        }
        val out = FloatArray(arr.size())
        for (i in 0 until arr.size()) {
            out[i] = arr.getDouble(i).toFloat()
        }
        view.setLandmarks(out)
    }

    @ReactProp(name = "mode")
    fun setMode(view: FaceMesh3DView, mode: String?) {
        view.setMode(mode ?: "overlay")
    }

    @ReactProp(name = "fitMode")
    fun setFitMode(view: FaceMesh3DView, fitMode: String?) {
        view.setFitMode(fitMode ?: "cover")
    }

    @ReactProp(name = "renderStyle")
    fun setRenderStyle(view: FaceMesh3DView, style: String?) {
        view.setRenderStyle(style ?: "depth")
    }

    @ReactProp(name = "mirror")
    fun setMirror(view: FaceMesh3DView, mirror: Boolean) {
        view.setMirror(mirror)
    }

    @ReactProp(name = "fullHead", defaultBoolean = true)
    fun setFullHead(view: FaceMesh3DView, fullHead: Boolean) {
        view.setFullHead(fullHead)
    }

    @ReactProp(name = "frameWidth")
    fun setFrameWidth(view: FaceMesh3DView, width: Float) {
        view.setFrameWidth(width)
    }

    @ReactProp(name = "frameHeight")
    fun setFrameHeight(view: FaceMesh3DView, height: Float) {
        view.setFrameHeight(height)
    }

    @ReactProp(name = "autoRotate")
    fun setAutoRotate(view: FaceMesh3DView, enabled: Boolean) {
        view.setAutoRotate(enabled)
    }
}
