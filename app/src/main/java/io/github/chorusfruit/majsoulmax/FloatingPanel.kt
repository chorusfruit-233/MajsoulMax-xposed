package io.github.chorusfruit.majsoulmax

import android.app.Activity
import android.content.Context
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.text.TextUtils
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewConfiguration
import android.view.ViewGroup
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import kotlin.math.abs
import kotlin.math.roundToInt

/** A normal, bounded child of the foreground window. Never uses a system overlay or a service. */
internal class FloatingPanel(private val preview: Boolean = false, private val onClose: () -> Unit = {}) {
    private var view: PanelView? = null
    private var advice = Advice.waiting
    private var policy = ""
    private var policyName = ""
    private var indicator = ""
    private var recommendation: String? = null
    private var collapsed: Boolean? = null
    private var closed = false
    private var xFraction = if (preview) 0.5f else 0f
    private var yFraction = if (preview) 0.78f else 0.12f
    private val onLayout = View.OnLayoutChangeListener { _, _, _, _, _, _, _, _, _ -> view?.position() }

    fun savePosition() = Bundle().apply {
        putFloat("x", xFraction)
        putFloat("y", yFraction)
        collapsed?.let { putBoolean("collapsed", it) }
        putBoolean("closed", closed)
    }

    fun restorePosition(state: Bundle) {
        xFraction = state.getFloat("x", xFraction).coerceIn(0f, 1f)
        yFraction = state.getFloat("y", yFraction).coerceIn(0f, 1f)
        if (state.containsKey("collapsed")) collapsed = state.getBoolean("collapsed")
        closed = state.getBoolean("closed")
    }

    fun attach(activity: Activity) {
        if (closed || activity.isDestroyed || activity.isFinishing) return
        val root = activity.window.decorView as? FrameLayout ?: return
        if (view?.parent === root) return
        detach()
        val box = PanelView(activity)
        view = box
        root.addView(box, FrameLayout.LayoutParams(WRAP, WRAP, Gravity.TOP or Gravity.START))
        root.addOnLayoutChangeListener(onLayout)
        box.addOnLayoutChangeListener(onLayout)
        box.render()
    }

    fun detach() {
        val box = view ?: return
        val root = box.parent as? ViewGroup
        root?.removeOnLayoutChangeListener(onLayout)
        box.removeOnLayoutChangeListener(onLayout)
        root?.removeView(box)
        view = null
    }

    fun refreshTiles() {
        view?.render(preserveScroll = true)
    }

    fun show(result: Advice, preserveScroll: Boolean = false) {
        if (closed) return
        if (!preserveScroll) {
            recommendation = null
            indicator = result.mortal?.indicator.orEmpty()
            policyName = result.mortal?.title.orEmpty()
            policy = if (result.mortal == null) "" else "$policyName · 分析中…"
        }
        advice = if (result.mortal == null) result else result.copy(mortal = null)
        view?.render(preserveScroll)
    }

    fun showMortal(decision: String?) {
        if (closed || policy.isEmpty()) return
        recommendation = decision
        policy = if (decision == null) "$policyName 不可用 · 显示本地参考" else "$policyName · $decision"
        view?.render(preserveScroll = true)
    }

    private inner class PanelView(context: Context) : LinearLayout(context) {
        private val density = resources.displayMetrics.density
        private fun dp(n: Int) = (n * density).roundToInt()
        private val mint = Color.rgb(134, 241, 204)
        private val pale = Color.rgb(209, 231, 225)
        private val gold = Color.rgb(255, 214, 139)
        private fun shape(fill: Int, radius: Int) = GradientDrawable().apply {
            setColor(fill)
            cornerRadius = dp(radius).toFloat()
        }
        private fun label(size: Int, ink: Int, bold: Boolean = false) = TextView(context).apply {
            setTextColor(ink)
            textSize = size.toFloat()
            includeFontPadding = false
            if (bold) setTypeface(Typeface.DEFAULT, Typeface.BOLD)
            gravity = Gravity.CENTER_VERTICAL
        }
        private val title = DragHandle(context).apply {
            setTextColor(pale)
            textSize = 13f
            includeFontPadding = false
            setTypeface(Typeface.DEFAULT, Typeface.BOLD)
            gravity = Gravity.CENTER_VERTICAL
        }
        private val minimize = label(22, pale)
        private val close = label(22, pale)
        private val heading = label(21, mint, true)
        private val policyLine = label(17, mint, true)
        private val reference = label(12, pale)
        private val metric = label(12, mint, true)
        private val reason = label(13, gold, true)
        private val counts = label(13, Color.WHITE, true)
        private val waits = label(13, Color.WHITE)
        private val other = label(12, pale)
        private val note = label(12, pale)
        private val neural = label(12, mint)
        private val forecast = label(12, mint)
        private val defense = label(13, gold, true)
        private val scroll = ScrollView(context)
        private val compact get() = collapsed ?: advice.idle

        init {
            orientation = VERTICAL
            layoutDirection = LAYOUT_DIRECTION_LTR
            elevation = dp(8).toFloat()
            isClickable = true
            clipToOutline = true
            importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_NO
            val bar = LinearLayout(context).apply {
                gravity = Gravity.CENTER_VERTICAL
                setPadding(dp(12), 0, 0, 0)
            }
            title.maxLines = 1
            title.ellipsize = TextUtils.TruncateAt.END
            title.setOnClickListener { toggle() }
            bar.addView(title, LayoutParams(0, MATCH, 1f))
            minimize.apply {
                text = "−"
                gravity = Gravity.CENTER
                contentDescription = "收起面板"
                setOnClickListener { toggle() }
            }
            close.apply {
                text = "×"
                gravity = Gravity.CENTER
                contentDescription = "关闭面板"
                setOnClickListener {
                    closed = true
                    detach()
                    onClose()
                }
            }
            bar.addView(minimize, dp(40), MATCH)
            bar.addView(close, dp(40), MATCH)
            addView(bar, MATCH, dp(40))

            val body = LinearLayout(context).apply {
                orientation = VERTICAL
                setPadding(dp(13), dp(2), dp(13), dp(13))
            }
            val lead = LinearLayout(context).apply { gravity = Gravity.CENTER_VERTICAL }
            lead.addView(heading, LayoutParams(0, WRAP, 1f))
            metric.setPadding(dp(8), dp(4), dp(8), dp(4))
            metric.background = shape(Color.rgb(34, 79, 68), 8)
            lead.addView(metric, WRAP, WRAP)
            body.addView(policyLine, MATCH, WRAP)
            reference.setPadding(0, dp(6), 0, dp(3))
            body.addView(reference, MATCH, WRAP)
            body.addView(lead, MATCH, WRAP)
            for (line in listOf(reason, counts, waits, neural, note, defense, other, forecast)) {
                line.setPadding(0, dp(6), 0, 0)
                body.addView(line, MATCH, WRAP)
            }
            scroll.addView(body, MATCH, WRAP)
            addView(scroll, MATCH, WRAP)
        }

        private fun toggle() {
            collapsed = !compact
            render()
        }

        private fun TextView.line(value: CharSequence) {
            text = value
            visibility = if (value.isEmpty()) GONE else VISIBLE
        }

        fun render(preserveScroll: Boolean = false) {
            val small = compact
            val label = if (preview) "离线试算" else "麻将助手"
            val context = if (advice.context.isNotBlank()) "  ·  ${advice.context}" else ""
            val summary = recommendation ?: if (advice.decision.isBlank()) advice.heading else "${advice.decision} · ${advice.heading}"
            title.text = if (small) "●  $summary" else "●  $label$context"
            title.setTextColor(if (small) mint else pale)
            title.contentDescription = if (small) "展开面板，$summary" else "$label，拖动可移动，轻点收起"
            minimize.visibility = if (small) GONE else VISIBLE
            close.visibility = minimize.visibility
            scroll.visibility = minimize.visibility
            background = shape(Color.argb(242, 13, 38, 35), if (small) 20 else 16).apply {
                setStroke(dp(1), Color.argb(90, 120, 224, 189))
            }
            TileArt.leadingTile(title, if (small) summary.substringAfterLast(" · ") else "", dp(27))
            policyLine.line(TileArt.inline(policy, dp(34)))
            reference.line(when {
                policy.isEmpty() -> ""
                indicator.isNotEmpty() -> "假设指示牌为$indicator · 以下为牌效参考"
                else -> "以下为牌效与规则参考"
            })
            TileArt.leadingTile(heading, advice.heading, dp(42))
            heading.line(advice.heading)
            metric.line(advice.decision.ifBlank { advice.metric })
            reason.line(advice.reason)
            counts.line(if (advice.counts.isBlank()) "" else "进张   ${advice.counts}")
            waits.setLineSpacing(dp(2).toFloat(), 1f)
            waits.line(TileArt.inline(advice.waits, dp(if ("×" in advice.waits) 33 else 27)))
            neural.line(advice.neural)
            other.line(TileArt.inline(advice.other, dp(25)))
            note.line(TileArt.inline(advice.note, dp(25)))
            defense.line(TileArt.inline(advice.defense, dp(25)))
            forecast.line(advice.forecast)
            if (!preserveScroll) scroll.scrollTo(0, 0)
            requestLayout()
        }

        private fun insets() = ViewCompat.getRootWindowInsets(this)?.getInsets(
            WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout(),
        )

        override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
            val i = insets()
            val w = MeasureSpec.getSize(widthMeasureSpec) - (i?.left ?: 0) - (i?.right ?: 0) - dp(16)
            val h = MeasureSpec.getSize(heightMeasureSpec) - (i?.top ?: 0) - (i?.bottom ?: 0) - dp(16)
            val target = when {
                !compact -> dp(248)
                advice.decision.isNotBlank() -> dp(176)
                else -> dp(128)
            }
            super.onMeasure(
                MeasureSpec.makeMeasureSpec(w.coerceIn(1, target), MeasureSpec.EXACTLY),
                MeasureSpec.makeMeasureSpec(h.coerceIn(1, dp(260)), MeasureSpec.AT_MOST),
            )
        }

        // Save relative positions so rotation, split screen and content changes
        // cannot strand a handle off-screen.
        fun position(left: Float? = null, top: Float? = null) {
            val root = parent as? ViewGroup ?: return
            val i = insets()
            val x0 = dp(8) + (i?.left ?: 0)
            val y0 = dp(8) + (i?.top ?: 0)
            val dx = (root.width - width - x0 - dp(8) - (i?.right ?: 0)).coerceAtLeast(0)
            val dy = (root.height - height - y0 - dp(8) - (i?.bottom ?: 0)).coerceAtLeast(0)
            if (left != null && dx > 0) xFraction = ((left - x0) / dx).coerceIn(0f, 1f)
            if (top != null && dy > 0) yFraction = ((top - y0) / dy).coerceIn(0f, 1f)
            // A SurfaceView game can leave the window transparent outside the
            // last laid-out panel. Move its actual bounds, including hit tests.
            val moveX = x0 + (xFraction * dx).roundToInt() - this.left
            val moveY = y0 + (yFraction * dy).roundToInt() - this.top
            if (moveX == 0 && moveY == 0) return
            if (moveX != 0) offsetLeftAndRight(moveX)
            if (moveY != 0) offsetTopAndBottom(moveY)

            // ViewRoot recomputes the SurfaceView transparent region after
            // layout, not on a translation/invalidate alone. Coalesce moves
            // into one traversal and never request another from onLayout.
            if (left != null && !root.isLayoutRequested) root.requestLayout()
        }

        private inner class DragHandle(context: Context) : TextView(context) {
            private val slop = ViewConfiguration.get(context).scaledTouchSlop
            private var startX = 0f
            private var startY = 0f
            private var panelLeft = 0
            private var panelTop = 0
            private var dragging = false

            override fun performClick() = super.performClick()

            override fun onTouchEvent(event: MotionEvent): Boolean {
                when (event.actionMasked) {
                    MotionEvent.ACTION_DOWN -> {
                        startX = event.rawX
                        startY = event.rawY
                        panelLeft = this@PanelView.left
                        panelTop = this@PanelView.top
                        dragging = false
                    }
                    MotionEvent.ACTION_MOVE -> {
                        val dx = event.rawX - startX
                        val dy = event.rawY - startY
                        if (abs(dx) > slop || abs(dy) > slop) dragging = true
                        if (dragging) position(panelLeft + dx, panelTop + dy)
                    }
                    MotionEvent.ACTION_UP -> if (!dragging) performClick()
                    MotionEvent.ACTION_CANCEL -> dragging = false
                }
                return true
            }
        }
    }

    private companion object {
        const val WRAP = ViewGroup.LayoutParams.WRAP_CONTENT
        const val MATCH = ViewGroup.LayoutParams.MATCH_PARENT
    }
}
