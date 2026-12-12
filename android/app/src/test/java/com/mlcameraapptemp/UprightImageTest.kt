package com.mlcameraapptemp

import android.app.Application
import android.graphics.Bitmap
import android.graphics.Color
import androidx.exifinterface.media.ExifInterface
import java.io.File
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [28], manifest = Config.NONE, application = Application::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
class UprightImageTest {
    @get:Rule val temporaryFolder = TemporaryFolder()

    // Six asymmetric cells make rotations and reflections distinguishable.
    private val colors = intArrayOf(Color.RED, Color.GREEN, Color.BLUE, Color.CYAN, Color.MAGENTA, Color.YELLOW)
    private val permutations = listOf(
        intArrayOf(0, 1, 2, 3, 4, 5), // 1 normal
        intArrayOf(2, 1, 0, 5, 4, 3), // 2 horizontal reflection
        intArrayOf(5, 4, 3, 2, 1, 0), // 3 180 degrees
        intArrayOf(3, 4, 5, 0, 1, 2), // 4 vertical reflection
        intArrayOf(0, 3, 1, 4, 2, 5), // 5 transpose
        intArrayOf(3, 0, 4, 1, 5, 2), // 6 90 degrees clockwise
        intArrayOf(5, 2, 4, 1, 3, 0), // 7 transverse
        intArrayOf(2, 5, 1, 4, 0, 3), // 8 270 degrees clockwise
    )

    @Test
    fun allEightOrientationsTransformEveryPixelToTheExpectedPosition() {
        for (orientation in 1..8) {
            val raw = Bitmap.createBitmap(colors, 3, 2, Bitmap.Config.ARGB_8888)
            val upright = UprightImage.transform(raw, orientation)
            val expectedWidth = if (orientation >= 5) 2 else 3
            val expectedHeight = if (orientation >= 5) 3 else 2
            assertEquals("width for EXIF $orientation", expectedWidth, upright.width)
            assertEquals("height for EXIF $orientation", expectedHeight, upright.height)
            assertEquals(Pair(expectedWidth, expectedHeight), UprightImage.dimensions(3, 2, orientation))
            val actual = IntArray(6)
            upright.getPixels(actual, 0, expectedWidth, 0, 0, expectedWidth, expectedHeight)
            assertArrayEquals("pixels for EXIF $orientation", permutations[orientation - 1].map { colors[it] }.toIntArray(), actual)
            upright.recycle()
        }
    }

    @Test
    fun jpegMetadataBoundsAndSampledDetectionCoordinatesMatchTheCensorImageForEveryOrientation() {
        for (orientation in 1..8) {
            val file = File(temporaryFolder.root, "orientation_$orientation.jpg")
            val source = Bitmap.createBitmap(120, 80, Bitmap.Config.ARGB_8888)
            for (y in 0 until 80) for (x in 0 until 120) source.setPixel(x, y, colors[(y / 40) * 3 + x / 40])
            file.outputStream().use { source.compress(Bitmap.CompressFormat.JPEG, 100, it) }
            source.recycle()
            ExifInterface(file).apply {
                setAttribute(ExifInterface.TAG_ORIENTATION, orientation.toString())
                saveAttributes()
            }

            // Detection may downsample more than censoring. Both must describe
            // the same upright pixels and expose full-resolution box scales.
            val detection = UprightImage.decode(32) { file.inputStream() }
            val censor = UprightImage.decode(2560) { file.inputStream() }
            val expectedBounds = if (orientation >= 5) Pair(80, 120) else Pair(120, 80)
            assertEquals(expectedBounds, UprightImage.readBounds { file.inputStream() })
            assertEquals(expectedBounds, Pair(censor.bitmap.width, censor.bitmap.height))
            assertEquals(expectedBounds.first, detection.fullWidth)
            assertEquals(expectedBounds.second, detection.fullHeight)
            val columns = if (orientation >= 5) 2 else 3
            val rows = if (orientation >= 5) 3 else 2
            for (cell in 0 until 6) {
                val x = ((cell % columns + 0.5) * detection.bitmap.width / columns).toInt()
                val y = ((cell / columns + 0.5) * detection.bitmap.height / rows).toInt()
                val maskX = (x * detection.scaleX).toInt()
                val maskY = (y * detection.scaleY).toInt()
                val expectedColor = colors[permutations[orientation - 1][cell]]
                assertColorNear(expectedColor, detection.bitmap.getPixel(x, y))
                assertColorNear(expectedColor, censor.bitmap.getPixel(maskX, maskY))
            }
            detection.bitmap.recycle()
            censor.bitmap.recycle()
        }
    }

    @Test
    fun undefinedOrientationIsUntransformed() {
        val raw = Bitmap.createBitmap(colors, 3, 2, Bitmap.Config.ARGB_8888)
        val upright = UprightImage.transform(raw, ExifInterface.ORIENTATION_UNDEFINED)
        assertEquals(Pair(3, 2), UprightImage.dimensions(3, 2, ExifInterface.ORIENTATION_UNDEFINED))
        assertEquals(raw, upright)
        upright.recycle()
    }

    private fun assertColorNear(expected: Int, actual: Int) {
        // JPEG decoding is lossy, so compare colors with a small channel tolerance.
        assertEquals(Color.red(expected).toDouble(), Color.red(actual).toDouble(), 30.0)
        assertEquals(Color.green(expected).toDouble(), Color.green(actual).toDouble(), 30.0)
        assertEquals(Color.blue(expected).toDouble(), Color.blue(actual).toDouble(), 30.0)
    }
}
