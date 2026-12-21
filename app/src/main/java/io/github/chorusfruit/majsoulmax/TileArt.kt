package io.github.chorusfruit.majsoulmax

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.Shader
import android.graphics.drawable.BitmapDrawable
import android.text.SpannableString
import android.text.Spanned
import android.text.style.ReplacementSpan
import android.widget.TextView
import java.io.InputStream
import java.util.zip.ZipFile

/** One small, immutable set of rendered tiles per process. No host resource IDs. */
internal object TileArt {
    val codes = listOf("m", "p", "s").flatMap { suit -> (0..9).map { "$it$suit" } } +
        (1..7).map { "${it}z" }

    private val honors = listOf("东风", "南风", "西风", "北风", "白板", "发财", "红中")
    fun name(code: String): String {
        if (code[1] == 'z') return honors[code[0] - '1']
        val number = if (code[0] == '0') "赤五" else "一二三四五六七八九"[code[0] - '1'].toString()
        return number + "万筒索"["mps".indexOf(code[1])]
    }

    private val byName = codes.associateBy(::name)
    private val names = Regex(byName.keys.joinToString("|"))

    fun leadingTile(label: TextView, value: String, height: Int) {
        val code = if (value == "建议拔北") "4z" else byName[value.substringAfter(' ')]
        val icon = code?.let { tiles[it] }?.let { bitmap ->
            BitmapDrawable(label.resources, bitmap).apply {
                setBounds(0, 0, height * bitmap.width / bitmap.height, height)
                isFilterBitmap = true
            }
        }
        label.compoundDrawablePadding = height / 6
        label.setCompoundDrawables(icon, null, null, null)
    }

    // The source string stays available to accessibility services. If a
    // particular artwork is absent, its original label remains readable.
    fun inline(value: String, height: Int): CharSequence {
        if (tiles.isEmpty() || value.isEmpty()) return value
        val line = SpannableString(value)
        names.findAll(value).forEach { match ->
            val tile = tiles[byName[match.value]] ?: return@forEach
            line.setSpan(TileSpan(tile, height), match.range.first, match.range.last + 1,
                Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        }
        return line
    }

    private class TileSpan(val tile: Bitmap, val height: Int) : ReplacementSpan() {
        private val width = height * tile.width / tile.height
        private val ink = Paint(Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG)
        override fun getSize(paint: Paint, text: CharSequence, start: Int, end: Int, fm: Paint.FontMetricsInt?): Int {
            fm?.let {
                val center = (paint.fontMetricsInt.ascent + paint.fontMetricsInt.descent) / 2
                it.ascent = center - height / 2
                it.descent = it.ascent + height
                it.top = it.ascent
                it.bottom = it.descent
            }
            return width
        }

        override fun draw(canvas: Canvas, text: CharSequence, start: Int, end: Int, x: Float,
                          top: Int, y: Int, bottom: Int, paint: Paint) {
            val left = x.toInt()
            val edge = y + (paint.fontMetricsInt.ascent + paint.fontMetricsInt.descent) / 2 - height / 2
            canvas.drawBitmap(tile, null, Rect(left, edge, left + width, edge + height), ink)
        }
    }

    @Volatile private var tiles: Map<String, Bitmap> = emptyMap()
    operator fun get(code: String) = tiles[code]

    // The game's AssetManager cannot resolve the module's bundled assets.
    fun fromModule(path: String) {
        if (tiles.isNotEmpty()) return
        ZipFile(path).use { apk ->
            load { name -> apk.getInputStream(checkNotNull(apk.getEntry("assets/$name"))) }
        }
    }

    @Synchronized fun load(open: (String) -> InputStream) {
        if (tiles.isNotEmpty()) return
        val options = BitmapFactory.Options().apply { inSampleSize = 4 }
        tiles = codes.associateWith { code ->
            val mark = open("tiles/$code.png").use {
                checkNotNull(BitmapFactory.decodeStream(it, null, options))
            }
            render(mark)
        }
    }

    // The CC0 artwork supplies only the ink. Draw a glazed face, bevel and
    // blue backing once at high resolution for both Compose and native views.
    private fun render(mark: Bitmap): Bitmap {
        val tile = Bitmap.createBitmap(150, 216, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(tile)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        fun layer(inset: Float, top: Float, bottom: Float, vararg colors: Int) {
            paint.shader = LinearGradient(0f, top, 0f, bottom, colors, null, Shader.TileMode.CLAMP)
            canvas.drawRoundRect(inset, top, 150f - inset, bottom, 15f - inset, 15f - inset, paint)
        }
        layer(0f, 0f, 216f, 0xff84939a.toInt(), 0xff3b5871.toInt(), 0xff203951.toInt())
        layer(2f, 10f, 213f, 0xff7196b9.toInt(), 0xff497caa.toInt())
        layer(2f, 2f, 206f, 0xfffeffff.toInt(), 0xffe8e5d9.toInt(), 0xffb6b6ae.toInt())
        layer(3f, 2f, 196f, 0xffffffff.toInt(), 0xfffffdf5.toInt(), 0xffede9dd.toInt())
        paint.shader = null
        canvas.drawBitmap(mark, null, Rect(9, 11, 141, 187), paint)
        tile.setHasMipMap(true)
        return tile
    }
}
