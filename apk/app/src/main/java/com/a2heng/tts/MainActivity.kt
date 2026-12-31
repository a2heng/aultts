package com.a2heng.tts

import android.Manifest
import android.app.Activity
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Typeface
import android.graphics.drawable.ColorDrawable
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.StateListDrawable
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.PowerManager
import android.os.SystemClock
import android.provider.Settings
import android.text.InputType
import android.text.Layout
import android.text.SpannableStringBuilder
import android.text.Spanned
import android.text.TextUtils
import android.text.style.BackgroundColorSpan
import android.text.style.ForegroundColorSpan
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.view.WindowInsets
import android.view.WindowInsetsController
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.util.Log
import java.io.DataOutputStream
import java.io.File
import java.io.FileOutputStream
import kotlin.math.abs
import kotlin.math.pow

private const val SR = 24000
private const val SPEED_MIN = 0.5f
private const val SPEED_MAX = 2.0f
private const val SPEED_STEP = 0.05f
private const val PITCH_MIN = -6f
private const val PITCH_MAX = 6f
private const val PITCH_STEP = 0.05f
private const val VOL_MIN = -16
private const val VOL_MAX = 16
private const val VOL_STEP = 2

private fun dbText(v: Int) = if (v > 0) "+$v dB" else "$v dB"

/**
 * 极简 View 界面：没有 Compose、没有动画、没有下拉弹层。
 * 四个参数都是「点一下切下一个」的按钮，整页就是一张等宽文本表单。
 */
class MainActivity : Activity() {
    private var dark = true
    private var textValue = "今天天气不错，我们出去走走吧。"
    private var handle = 0L

    private lateinit var edit: EditText
    private lateinit var voiceBtn: Button
    private lateinit var threadBtn: Button
    private lateinit var frontBtn: Button
    private lateinit var backBtn: Button
    private lateinit var speedText: TextView
    private lateinit var pitchText: TextView
    private lateinit var volumeText: TextView
    private lateinit var keepTitle: TextView
    private lateinit var keepLine: TextView

    private lateinit var voices: List<VoiceCatalog.Voice>
    private var voiceName = "NV1"
    private var threadLabel = "默认"
    private var speedValue = 1.0f
    private var pitchValue = 0.0f
    private var volumeValue = 0

    // 合并到主页的调试 / CLI + A/B 状态
    private val ui = android.os.Handler(android.os.Looper.getMainLooper())
    private val tag = "aultts"
    private var logText = ""
    private lateinit var logScroll: ScrollView
    private lateinit var logView: TextView
    private lateinit var cmdInput: EditText
    private var sysTts: TextToSpeech? = null
    private var sysEngine: String? = null
    private var sysEngineIdx = 0
    private var pending: (() -> Unit)? = null
    private lateinit var ttsSelName: TextView
    @Volatile private var abAbort = false
    private var abWhich: String? = null
    private var abTrack: android.media.AudioTrack? = null

    private val bg: Int get() = if (dark) Color.BLACK else Color.WHITE
    private val fg: Int get() = if (dark) Color.WHITE else Color.BLACK
    private val dim: Int get() = if (dark) 0xFFB0B0B0.toInt() else 0xFF444444.toInt()
    private val line: Int get() = if (dark) 0xFF555555.toInt() else 0xFF999999.toInt()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        AppContextHolder.ctx = applicationContext
        dark = Engine.Settings.dark(this)
        voices = VoiceCatalog.get(this)
        voiceName = Engine.Settings.voice(this).let { name ->
            if (voices.any { it.name == name }) name else voices.first().name
        }
        val savedThreads = Engine.Settings.threads(this)
            .coerceAtMost(Runtime.getRuntime().availableProcessors().coerceIn(1, 4))
        threadLabel = if (savedThreads <= 0) "默认" else savedThreads.toString()
        speedValue = Engine.Settings.speed(this).coerceIn(SPEED_MIN, SPEED_MAX)
        pitchValue = Engine.Settings.pitch(this).coerceIn(PITCH_MIN, PITCH_MAX)
        volumeValue = Engine.Settings.volume(this).coerceIn(VOL_MIN, VOL_MAX)

        if (intent?.getStringExtra("bench_system") != null) {
            BenchSystem.run(
                applicationContext,
                intent.getStringExtra("text") ?: "今天天气不错，我们出去走走吧。",
                maxOf(1, intent.getIntExtra("loops", 10)),
                intent.getIntExtra("rate", 100),
                intent.getIntExtra("pitch", 100),
                intent.getStringExtra("engine"),
            )
        }
        if (intent?.getStringExtra("bench") != null) {
            Bench.run(
                applicationContext,
                intent.getStringExtra("text") ?: "今天天气不错，我们出去走走吧。",
                intent.getIntExtra("threads", 0),
                maxOf(1, intent.getIntExtra("loops", 10)),
                intent.getBooleanExtra("lowpow", false),
                intent.getLongExtra("mask", 0),
                intent.getLongExtra("cancel_ms", 0),
                intent.getStringExtra("env"),
                intent.getFloatExtra("speed", 1f),
                intent.getFloatExtra("pitch", 0f),
                intent.getBooleanExtra("light", true),
                intent.getIntExtra("volume", 0),
                intent.getStringExtra("voice"),
                if (intent.hasExtra("speaker")) intent.getIntExtra("speaker", 0) else null,
            )
        }
        if (Build.VERSION.SDK_INT >= 33 &&
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), 77)
        }
        if (Engine.Settings.keepalive(applicationContext) && !KeepAliveService.running) {
            runCatching {
                startForegroundService(Intent(this, KeepAliveService::class.java))
            }
        }
        window.setSoftInputMode(
            android.view.WindowManager.LayoutParams.SOFT_INPUT_STATE_ALWAYS_HIDDEN or
                android.view.WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE
        )
        Samples.load(this)
        CliLog.sink = { line -> log(line) }
        setContentView(buildUi())
        applyWindow()
        currentFocus?.clearFocus()
        if (logText.isEmpty()) {
            log("aultts 已就绪。输入 help 看调试命令。")
            log("wav 目录：${outDir().absolutePath}")
        }
        handleIntent(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleIntent(intent)
    }

    private fun handleIntent(intent: Intent?) {
        if (intent == null) return
        intent.getStringExtra("cmd")?.takeIf { it.isNotBlank() }?.let { runLine(it) }
        intent.getStringExtra("ab_text")?.takeIf { it.isNotBlank() }?.let {
            if (::edit.isInitialized) {
                edit.setText(it)
                edit.setSelection(it.length)
            }
            textValue = it
            Engine.Settings.prefs(this).edit().putString("draft_text", it).apply()
        }
        val abPlay = intent.getStringExtra("ab_play")
        if (!abPlay.isNullOrBlank()) {
            toggleAb(if (abPlay == "system") "sys" else "ours")
        }
        intent.getStringExtra("text")?.takeIf { it.isNotBlank() }?.let { tx ->
            if (::edit.isInitialized) {
                edit.setText(tx)
                edit.setSelection(tx.length)
            }
            textValue = tx
            val hasEngine = intent.hasExtra("engine")
            val voice = intent.getStringExtra("voice")
            runLine(
                if (voice != null || hasEngine) "sys $tx" +
                    (voice?.let { v -> " voice=$v" } ?: "") +
                    (intent.getStringExtra("engine")?.let { e -> " engine=$e" } ?: "")
                else "synth $tx"
            )
        }
    }

    override fun onResume() {
        super.onResume()
        refreshKeep()
        // 和 A/B 页共用同一份草稿
        val draft = Engine.Settings.prefs(this).getString("draft_text", null)
        if (draft != null && ::edit.isInitialized && draft != edit.text.toString()) {
            edit.setText(draft)
            edit.setSelection(draft.length)
            textValue = draft
        }
    }

    override fun onPause() {
        textValue = if (::edit.isInitialized) edit.text.toString() else textValue
        if (::edit.isInitialized) {
            Engine.Settings.prefs(this).edit().putString("draft_text", textValue).apply()
        }
        stopAb(null)
        super.onPause()
    }

    override fun onDestroy() {
        stopAb(null)
        CliLog.sink = null
        sysTts?.shutdown()
        sysTts = null
        super.onDestroy()
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray,
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        refreshKeep()
    }

    // ---- 主题 ----------------------------------------------------------------

    private fun applyWindow() {
        window.statusBarColor = bg
        window.navigationBarColor = bg
        if (Build.VERSION.SDK_INT >= 30) {
            // Android 15+ 强制 edge-to-edge；内容自己吃 inset，标题才不会压到状态栏
            window.setDecorFitsSystemWindows(false)
        }
        window.setBackgroundDrawable(ColorDrawable(bg))
        if (Build.VERSION.SDK_INT >= 30) {
            val light = WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS or
                WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS
            window.insetsController?.setSystemBarsAppearance(if (dark) 0 else light, light)
        } else {
            @Suppress("DEPRECATION")
            window.decorView.systemUiVisibility =
                if (dark) 0 else View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR
        }
    }

    private fun toggleTheme() {
        textValue = if (::edit.isInitialized) edit.text.toString() else textValue
        dark = !dark
        Engine.Settings.setDark(this, dark)
        window.setSoftInputMode(
            android.view.WindowManager.LayoutParams.SOFT_INPUT_STATE_ALWAYS_HIDDEN or
                android.view.WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE
        )
        Samples.load(this)
        setContentView(buildUi())
        applyWindow()
        currentFocus?.clearFocus()
    }

    // ---- 控件 ----------------------------------------------------------------

    private fun dp(v: Int) = (v * resources.displayMetrics.density).toInt()

    private fun border(fill: Int = Color.TRANSPARENT): GradientDrawable =
        GradientDrawable().apply {
            setColor(fill)
            setStroke(dp(1), line)
        }

    /** 点击即反馈：按下态立刻换底色，不等业务处理（即使引擎在后台忙）。 */
    private fun cellBackground(): StateListDrawable {
        val normal = GradientDrawable().apply { setColor(bg) }
        val pressed = GradientDrawable().apply {
            setColor(if (dark) 0xFF3A3A3A.toInt() else 0xFFD0D0D0.toInt())
        }
        return StateListDrawable().apply {
            addState(intArrayOf(android.R.attr.state_pressed), pressed)
            addState(intArrayOf(), normal)
        }
    }

    private fun label(text: String, size: Float = 13f, bold: Boolean = false): TextView =
        TextView(this).apply {
            this.text = text
            setTextColor(if (bold) fg else dim)
            setTextSize(size)
            typeface = if (bold) Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
            else Typeface.MONOSPACE
            setPadding(0, dp(3), 0, dp(3))
        }

    private fun button(text: String, onClick: () -> Unit): Button =
        Button(this).apply {
            this.text = text
            isAllCaps = false
            setTextSize(14f)
            setTextColor(fg)
            typeface = Typeface.MONOSPACE
            background = border()
            stateListAnimator = null
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            minWidth = 0
            minimumWidth = 0
            minHeight = 0
            minimumHeight = dp(40)
            setPadding(dp(10), dp(6), dp(10), dp(6))
            setOnClickListener { onClick() }
        }

    private fun spaced(a: View, b: View): LinearLayout =
        LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            addView(a, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
            addView(View(this@MainActivity), LinearLayout.LayoutParams(dp(8), 1))
            addView(b, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        }

    private fun field(name: String, value: String, onClick: () -> Unit): LinearLayout =
        LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(label(name, 12f))
            val b = button(value, onClick)
            addView(b, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))
            when (name) {
                "说话人" -> voiceBtn = b
                "线程" -> threadBtn = b
            }
        }

    private fun cell(text: String, onClick: () -> Unit) = Button(this).apply {
        this.text = text
        isAllCaps = false
        setTextSize(13f)
        setTextColor(fg)
        typeface = Typeface.MONOSPACE
        background = cellBackground()
        stateListAnimator = null
        maxLines = 1
        ellipsize = TextUtils.TruncateAt.END
        minWidth = 0
        minimumWidth = 0
        minHeight = 0
        minimumHeight = 0
        setPadding(dp(4), 0, dp(4), 0)
        gravity = Gravity.CENTER
        setOnClickListener { onClick() }
    }

    private fun sheetCell(view: View, span: Float = 1f): Pair<View, Float> = view to span

    private fun infoCell(title: String, sub: String): LinearLayout =
        LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(6), dp(2), dp(4), dp(2))
            gravity = Gravity.CENTER_VERTICAL
            addView(TextView(this@MainActivity).apply {
                text = title
                textSize = 13f
                typeface = Typeface.MONOSPACE
                setTextColor(fg)
                maxLines = 1
            })
            addView(TextView(this@MainActivity).apply {
                text = sub
                textSize = 10f
                typeface = Typeface.MONOSPACE
                setTextColor(dim)
                maxLines = 1
                ellipsize = TextUtils.TruncateAt.END
            })
        }

    /** 网格行：单元格按权重均分整行，列分割线按 1/4 单位绘制，保证各行与表头 A-D 精确对齐。 */
    private inner class GridRow(
        ctx: Context,
        private val gutterW: Int,
        private val cuts: List<Float>,
    ) : LinearLayout(ctx) {
        override fun dispatchDraw(canvas: Canvas) {
            super.dispatchDraw(canvas)
            val stroke = dp(1).toFloat()
            val half = stroke / 2f
            val paint = Paint().apply { color = line }
            val contentLeft = paddingLeft.toFloat() + gutterW
            val contentW = (width - paddingLeft - paddingRight - gutterW).toFloat()
            for (c in cuts) {
                val x = contentLeft + contentW * (c / 4f)
                canvas.drawRect(x - half, 0f, x + half, height.toFloat(), paint)
            }
        }
    }

    /** Excel 风格表格：左侧行号 + 顶部 A-D 列标，单元格共用同一套网格线。 */
    private fun spreadsheet(
        rows: List<Pair<Int, List<Pair<View, Float>>>>,
    ): LinearLayout {
        val headBg = if (dark) 0xFF1C1C1C.toInt() else 0xFFE9E9E9.toInt()
        val gutterW = dp(22)

        fun gutterCell(text: String, bold: Boolean = false) = TextView(this).apply {
            this.text = text
            textSize = 10f
            typeface = Typeface.create(Typeface.MONOSPACE,
                if (bold) Typeface.BOLD else Typeface.NORMAL)
            setTextColor(dim)
            gravity = Gravity.CENTER
            setBackgroundColor(headBg)
        }

        val table = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackground(border(bg))
            setPadding(dp(1), dp(1), dp(1), dp(1))
        }

        // 列标行：B2 风格 = 角落留空 + A/B/C/D
        val header = GridRow(this, gutterW, listOf(0f, 1f, 2f, 3f)).apply {
            orientation = LinearLayout.HORIZONTAL
            setBackgroundColor(headBg)
        }
        header.addView(gutterCell(""), LinearLayout.LayoutParams(gutterW, ViewGroup.LayoutParams.MATCH_PARENT))
        for (ch in listOf("A", "B", "C", "D")) {
            header.addView(gutterCell(ch, true),
                LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 1f))
        }
        table.addView(header, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, dp(20)))

        rows.forEachIndexed { idx, (height, cells) ->
            table.addView(View(this@MainActivity).apply { setBackgroundColor(line) },
                LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(1)))
            val cuts = mutableListOf(0f)
            var acc = 0f
            for ((_, weight) in cells) {
                acc += weight
                if (acc < 4f) cuts.add(acc)
            }
            val row = GridRow(this, gutterW, cuts).apply {
                orientation = LinearLayout.HORIZONTAL
                setBackgroundColor(bg)
            }
            row.addView(gutterCell((idx + 1).toString()),
                LinearLayout.LayoutParams(gutterW, ViewGroup.LayoutParams.MATCH_PARENT))
            cells.forEach { (view, weight) ->
                view.layoutParams?.let { view.layoutParams = it }
                row.addView(view, LinearLayout.LayoutParams(
                    0, ViewGroup.LayoutParams.MATCH_PARENT, weight))
            }
            // 补齐到 4 列，保证右侧网格齐整
            var used = acc
            while (used < 4f) {
                val w = minOf(1f, 4f - used)
                row.addView(View(this@MainActivity).apply { setBackgroundColor(bg) },
                    LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, w))
                used += w
            }
            table.addView(row, LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(height)))
        }
        return table
    }

    private fun compactAction(text: String, onClick: () -> Unit) = Button(this).apply {
        this.text = text
        isAllCaps = false
        setTextSize(15f)
        setTextColor(fg)
        typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
        background = cellBackground()
        stateListAnimator = null
        minWidth = 0
        minimumWidth = 0
        minHeight = 0
        minimumHeight = 0
        setPadding(0, 0, 0, 0)
        gravity = Gravity.CENTER
        setOnClickListener { onClick() }
    }

    private fun fillSample(cat: String) {
        val s = Samples.random(cat)
        if (s.isEmpty() || !::edit.isInitialized) return
        edit.setText(s)
        edit.setSelection(s.length)
        textValue = s
        Engine.Settings.prefs(this).edit().putString("draft_text", s).apply()
    }

    private fun gridLine(cells: List<Pair<View, Float>>): LinearLayout =
        LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            for ((i, pair) in cells.withIndex()) {
                if (i > 0) {
                    addView(View(this@MainActivity).apply { setBackgroundColor(line) },
                        LinearLayout.LayoutParams(dp(1), ViewGroup.LayoutParams.MATCH_PARENT))
                }
                addView(pair.first, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, pair.second))
            }
        }

    private fun gridTable(rows: List<List<Pair<View, Float>>>): LinearLayout =
        LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackground(border(bg))
            setPadding(dp(1), dp(1), dp(1), dp(1))
            rows.forEachIndexed { i, cells ->
                if (i > 0) {
                    addView(View(this@MainActivity).apply { setBackgroundColor(line) },
                        LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(1)))
                }
                addView(gridLine(cells), LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))
            }
        }

    private fun divider(): View =
        View(this).apply {
            setBackgroundColor(line)
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(1)
            ).apply { topMargin = -dp(1); bottomMargin = dp(6) }
        }

    private fun buildUi(): View {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(bg)
            setPadding(dp(8), dp(4), dp(8), dp(6))
        }

        edit = EditText(this).apply {
            setText(textValue)
            setSelection(text.length)
            setTextColor(fg)
            setHintTextColor(dim)
            hint = "输入要朗读的文本"
            textSize = 13f
            typeface = Typeface.MONOSPACE
            setLineSpacing(0f, 1.05f)
            includeFontPadding = false
            gravity = Gravity.TOP or Gravity.START
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE
            background = null
            setPadding(dp(6), dp(5), dp(4), dp(4))
        }

        // 顶栏：标题 + 右侧版本号 + 主题按钮
        val titleRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            addView(TextView(this@MainActivity).apply {
                text = "aultts"
                textSize = 20f
                typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
                setTextColor(fg)
                gravity = Gravity.CENTER_VERTICAL
                setPadding(dp(6), 0, dp(6), 0)
            }, LinearLayout.LayoutParams(dp(160), dp(32)))
            addView(View(this@MainActivity), LinearLayout.LayoutParams(
                0, 1, 1f))
            addView(TextView(this@MainActivity).apply {
                text = "v" + versionName()
                textSize = 15f
                typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
                setTextColor(fg)
                setPadding(dp(6), 0, dp(8), 0)
            })
            addView(cell(if (dark) "白底" else "黑底") { toggleTheme() }.apply {
                background = border(bg)
            }, LinearLayout.LayoutParams(dp(64), dp(34)))
        }
        root.addView(titleRow, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, dp(38)))

        voiceBtn = cell("说话人 · " + voiceLabel()) { cycleVoice() }
        threadBtn = cell("线程 · " + threadLabel) { cycleThreads() }
        speedText = label(String.format(java.util.Locale.US, "%.2f×", speedValue))
        pitchText = label(String.format(java.util.Locale.US, "%+.2f", pitchValue))
        volumeText = label(dbText(volumeValue))
        val resetBtn = cell("恢复默认") { reset() }

        keepTitle = TextView(this).apply {
            textSize = 13f
            typeface = Typeface.MONOSPACE
            setTextColor(fg)
            gravity = Gravity.CENTER
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        }
        keepLine = TextView(this).apply {
            textSize = 10f
            typeface = Typeface.MONOSPACE
            setTextColor(dim)
            gravity = Gravity.CENTER
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        }
        val keepCell = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            setPadding(dp(4), dp(2), dp(4), dp(2))
            background = cellBackground()
            isClickable = true
            isFocusable = true
            addView(keepTitle)
            addView(keepLine)
            setOnClickListener { toggleKeep() }
        }

        logView = TextView(this).apply {
            text = renderAnsi(logText)
            textSize = 12f
            typeface = Typeface.MONOSPACE
            setTextColor(fg)
            includeFontPadding = false
            setLineSpacing(0f, 0.92f)
            setPadding(dp(4), dp(2), dp(4), dp(2))
            gravity = Gravity.TOP
            setTextIsSelectable(false)
        }
        logScroll = ScrollView(this).apply {
            isVerticalScrollBarEnabled = true
            isFillViewport = false
            addView(logView, ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))
        }
        cmdInput = EditText(this).apply {
            setTextColor(fg)
            setHintTextColor(dim)
            hint = "命令，如 synth 你好 out=demo"
            textSize = 12f
            typeface = Typeface.MONOSPACE
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
            background = null
            setPadding(dp(6), 0, dp(4), 0)
            gravity = Gravity.CENTER_VERTICAL
            maxLines = 1
        }

        // 默认从系统实际安装的 TTS 引擎里选第一个（不含本 App，也没有“系统默认”混合项）
        ensureSysEngineSelected()
        val rows = mutableListOf<Pair<Int, List<Pair<View, Float>>>>()

        // 标准行 ROW_H；仅第 3 行（文本输入 84dp）和第 11 行（CLI 日志 3 个标准行）多行
        val ROW_H = 38
        frontBtn = cell(frontLabel()) { toggleFront() }
        backBtn = cell(backLabel()) { toggleBack() }
        // 示例分类（一行 4 格，与整张表同网格）
        val cats = Samples.categories.map { it.name }
        var ci = 0
        while (ci < cats.size) {
            val line = mutableListOf<Pair<View, Float>>()
            repeat(4) {
                val cat = cats.getOrNull(ci++)
                if (cat != null) line.add(cell(cat) { fillSample(cat) } to 1f)
                else line.add(View(this@MainActivity).apply { setBackgroundColor(bg) } to 1f)
            }
            rows.add(ROW_H to line)
        }

        rows.add(84 to listOf(sheetCell(edit, 4f)))
        rows.add(ROW_H to listOf(voiceBtn to 2f, threadBtn to 2f))
        rows.add(ROW_H to listOf(
            stepper("语速", speedText, { bumpSpeed(-SPEED_STEP) }, { bumpSpeed(SPEED_STEP) }) to 2f,
            stepper("音高", pitchText, { bumpPitch(-PITCH_STEP) }, { bumpPitch(PITCH_STEP) }) to 2f,
        ))
        rows.add(ROW_H to listOf(
            stepper("音量", volumeText, { bumpVolume(-VOL_STEP) }, { bumpVolume(VOL_STEP) }) to 2f,
            frontBtn to 1f,
            backBtn to 1f,
        ))
        rows.add(ROW_H to listOf(
            resetBtn to 2f,
            cell("播放当前应用") { toggleAb("ours") } to 2f,
        ))
        rows.add(ROW_H to listOf(
            sheetCell(ttsSelectorCell(), 2f),
            cell("播放左侧应用") { toggleAb("sys") } to 2f,
        ))
        rows.add(ROW_H to listOf(
            keepCell to 2f,
            cell("打开系统TTS设置") { openTtsSettings() } to 2f,
        ))
        rows.add((ROW_H * 3) to listOf(sheetCell(logScroll, 4f)))
        rows.add(ROW_H to listOf(
            sheetCell(cmdInput, 2f),
            cell("执行") { runLine(cmdInput.text.toString()) } to 1f,
            cell("清空") {
                logText = ""
                logView.text = ""
                logScroll.scrollTo(0, 0)
            } to 1f,
        ))
        rows.add(ROW_H to listOf(
            cell("项目主页") { openUrl(PROJECT_URL) } to 4f,
        ))
        rows.add(ROW_H to listOf(
            cell("用户词典") { openUserDict() } to 4f,
        ))

        refreshAbControls()
        refreshKeep()
        if (Engine.Settings.keepalive(this)) {
            ui.postDelayed({ refreshKeep() }, 300)
        }
        root.addView(spreadsheet(rows), LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))

        val scroll = ScrollView(this).apply {
            setBackgroundColor(bg)
            isFillViewport = true
            isFocusableInTouchMode = true
        }
        scroll.addView(root, ViewGroup.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))
        if (Build.VERSION.SDK_INT >= 30) {
            scroll.setOnApplyWindowInsetsListener { v, insets ->
                val i = insets.getInsets(
                    WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout())
                v.setPadding(i.left, i.top, i.right, i.bottom)
                insets
            }
        }
        return scroll
    }

    private fun frontLabel(): String =
        if (Engine.Settings.frontLight(this)) "M2 · 轻量" else "M2 · 完整"
    private fun backLabel(): String =
        if (Engine.Settings.light(this)) "后端 · 轻量" else "后端 · 完整"

    private fun toggleFront() {
        if (BuildConfig.M2_LIGHT_ONLY) {
            log("本 APK 仅打包 M2 轻量 Q8 权重")
            frontBtn.text = frontLabel()
            return
        }
        val light = !Engine.Settings.frontLight(this)
        Engine.setFrontLight(this, light)
        frontBtn.text = frontLabel()
        log("M2 切换：${if (light) "轻量 Q8+SIMD" else "完整 FP32+SIMD"}")
    }

    private fun toggleBack() {
        if (BuildConfig.V6_LIGHT_ONLY) {
            log("本 APK 仅打包后端轻量 Q8 权重")
            backBtn.text = backLabel()
            return
        }
        if (BuildConfig.V6_FULL_ONLY) {
            log("本 APK 仅打包后端全量 FP32 权重")
            backBtn.text = backLabel()
            return
        }
        val light = !Engine.Settings.light(this)
        Engine.setLight(this, light)
        backBtn.text = backLabel()
        log("后端切换：${if (light) "轻量 W8A8+SIMD" else "完整 FP32+SIMD"}")
    }

    private fun openUrl(url: String) {
        runCatching {
            startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(url)))
        }.onFailure { log("打不开链接：$url") }
    }

    private fun openUserDict() {
        startActivity(Intent(this, UserDictActivity::class.java))
        overridePendingTransition(0, 0)
    }

    private fun voiceLabel(): String {
        val v = VoiceCatalog.byName(this, voiceName)
        return v?.label ?: "NV1 · 中文"
    }

    private fun setStatus(text: String) {
        // 状态不再占表格中间一行，直接打印到调试区
        log(text)
    }

    private fun availableSysEngines(): List<String> {
        val list = runCatching {
            packageManager.queryIntentServices(
                Intent(TextToSpeech.Engine.INTENT_ACTION_TTS_SERVICE), 0
            )
        }.getOrDefault(emptyList())
        return list.mapNotNull { it.serviceInfo?.packageName }
            .filter { it != packageName }
            .distinct()
    }

    private fun ensureSysEngineSelected() {
        val engines = availableSysEngines()
        if (engines.isEmpty()) {
            sysEngine = null
            sysEngineIdx = 0
        } else if (sysEngine == null || sysEngine !in engines) {
            sysEngine = engines[0]
            sysEngineIdx = 0
        } else {
            sysEngineIdx = engines.indexOf(sysEngine).coerceAtLeast(0)
        }
    }

    private fun sysEngineLabel(): String = sysEngine ?: "无可用 TTS"

    /** 包名按字母断行：每个字符后插入零宽空格，避免 Android 按单词/点号断行。 */
    private fun letterBreak(s: String): String {
        val sb = StringBuilder(s.length * 2)
        for (ch in s) {
            sb.append(ch)
            sb.append('\u200B')
        }
        return sb.toString()
    }

    private fun ttsSelectorCell(): TextView {
        ttsSelName = TextView(this).apply {
            text = letterBreak(sysEngineLabel())
            textSize = 10f
            typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
            setTextColor(fg)
            gravity = Gravity.CENTER
            setPadding(dp(4), dp(1), dp(4), dp(1))
            maxLines = 2
            setSingleLine(false)
            breakStrategy = Layout.BREAK_STRATEGY_SIMPLE
            hyphenationFrequency = Layout.HYPHENATION_FREQUENCY_NONE
            ellipsize = TextUtils.TruncateAt.END
            setLineSpacing(0f, 0.95f)
            setAutoSizeTextTypeUniformWithConfiguration(7, 10, 1, TypedValue.COMPLEX_UNIT_SP)
            background = cellBackground()
            setOnClickListener { switchSysEngine(1) }
        }
        return ttsSelName
    }

    /** 静态变量在进程重建后会丢；服务其实还在跑时再向 ActivityManager 查一次。 */
    private fun keepAliveRunning(): Boolean {
        if (KeepAliveService.running) return true
        val am = getSystemService(android.app.ActivityManager::class.java) ?: return false
        return runCatching {
            @Suppress("DEPRECATION")
            am.getRunningServices(Int.MAX_VALUE).any {
                it.service.packageName == packageName &&
                    it.service.className == KeepAliveService::class.java.name
            }
        }.getOrDefault(false)
    }

    private fun refreshKeep() {
        if (!::keepTitle.isInitialized) return
        val pm = getSystemService(PowerManager::class.java)
        val batteryOk = pm.isIgnoringBatteryOptimizations(packageName)
        val notifOk = Build.VERSION.SDK_INT < 33 ||
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) ==
            PackageManager.PERMISSION_GRANTED
        val running = keepAliveRunning()
        keepTitle.text = if (running) "保活 · 运行中" else "保活 · 已停止"
        keepLine.text = "白名单 ${if (batteryOk) "✓" else "✗"} · 通知 ${if (notifOk) "✓" else "✗"}"
    }

    // ---- 参数轮换 -------------------------------------------------------------

    /** 点击主页说话人名字轮换说话人（当前只有 NV1，后续可追加 NAN1 等）。 */
    private fun cycleVoice() {
        val i = voices.indexOfFirst { it.name == voiceName }.coerceAtLeast(0)
        voiceName = voices[(i + 1) % voices.size].name
        voiceBtn.text = "说话人 · " + voiceLabel()
        log("说话人轮换：${voiceLabel()}（共 ${voices.size} 位）")
        persist()
        Engine.setVoice(this, voiceName)
    }

    private fun cycleThreads() {
        val opts = threadOptions()
        val i = opts.indexOf(threadLabel).coerceAtLeast(0)
        threadLabel = opts[(i + 1) % opts.size]
        threadBtn.text = "线程 · " + threadLabel
        persist()
    }

    private fun bumpSpeed(d: Float) {
        speedValue = (Math.round((speedValue + d).coerceIn(SPEED_MIN, SPEED_MAX) * 20) / 20f)
        speedText.text = String.format(java.util.Locale.US, "%.2f×", speedValue)
        persist()
    }

    private fun bumpPitch(d: Float) {
        pitchValue = (Math.round((pitchValue + d).coerceIn(PITCH_MIN, PITCH_MAX) * 20) / 20f)
        pitchText.text = String.format(java.util.Locale.US, "%+.2f", pitchValue)
        persist()
    }

    /** 一个单元格内的紧凑步进器：[语速/音高][−] | [值][+]；左右半区各占整格一半（对应 A/C 列）。 */
    private fun stepper(title: String, value: TextView,
                        onMinus: () -> Unit, onPlus: () -> Unit): LinearLayout {
        value.gravity = Gravity.CENTER
        value.setTextColor(fg)
        value.typeface = Typeface.MONOSPACE
        value.textSize = 13f
        val titleView = TextView(this).apply {
            text = title
            textSize = 13f
            typeface = Typeface.MONOSPACE
            setTextColor(dim)
            gravity = Gravity.CENTER
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            setPadding(dp(4), 0, dp(2), 0)
        }
        val minus = compactAction("−", onMinus)
        val plus = compactAction("+", onPlus)
        val vline = { View(this).apply { setBackgroundColor(line) } }
        fun half(first: View, second: View, w1: Float, w2: Float): LinearLayout =
            LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                addView(first, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, w1))
                addView(vline(), LinearLayout.LayoutParams(dp(1), ViewGroup.LayoutParams.MATCH_PARENT))
                addView(second, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, w2))
            }
        val row = object : LinearLayout(this@MainActivity) {
            override fun dispatchDraw(canvas: Canvas) {
                super.dispatchDraw(canvas)
                val stroke = dp(1).toFloat()
                val x = width / 2f
                val paint = Paint().apply { color = line }
                canvas.drawRect(x - stroke / 2f, 0f, x + stroke / 2f, height.toFloat(), paint)
            }
        }
        row.orientation = LinearLayout.HORIZONTAL
        row.gravity = Gravity.CENTER_VERTICAL
        row.addView(half(titleView, minus, 1.3f, 0.8f),
            LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 1f))
        row.addView(half(value, plus, 1.3f, 0.8f),
            LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 1f))
        return row
    }

    private fun bumpVolume(d: Int) {
        volumeValue = (volumeValue + d).coerceIn(VOL_MIN, VOL_MAX)
        volumeText.text = dbText(volumeValue)
        Engine.Settings.setVolume(this, volumeValue)
    }

    private fun threadOptions(): List<String> {
        // 有效并行度封顶 4：8 核大小核真机 8 线程受小核拖尾/同步开销反而退化。
        val cores = Runtime.getRuntime().availableProcessors().coerceIn(1, 4)
        val out = mutableListOf("默认")
        var n = 1
        while (n <= cores) {
            out.add(n.toString())
            n *= 2
        }
        return out
    }

    private fun threadsValue(): Int =
        if (threadLabel == "默认") 0
        else threadLabel.toInt().coerceAtMost(Runtime.getRuntime().availableProcessors().coerceIn(1, 4))

    private fun persist() {
        Engine.Settings.save(
            this,
            threadsValue(),
            speedValue,
            pitchValue,
            voiceName,
        )
    }

    private fun reset() {
        textValue = if (::edit.isInitialized) edit.text.toString() else textValue
        val wasDark = dark
        Engine.Settings.reset(this)
        // 恢复默认后即时切换已加载的引擎，避免界面显示轻量但句柄仍停在完整模型。
        Engine.setLight(this, true)
        Engine.setFrontLight(this, true)
        voiceName = VoiceCatalog.defaultName(this)
        threadLabel = "默认"
        speedValue = 1.0f
        pitchValue = 0.0f
        volumeValue = 0
        dark = true
        Engine.setVoice(this, voiceName)
        if (!wasDark) {
            window.setSoftInputMode(
                android.view.WindowManager.LayoutParams.SOFT_INPUT_STATE_ALWAYS_HIDDEN or
                    android.view.WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE
            )
            Samples.load(this)
            setContentView(buildUi())
            applyWindow()
            currentFocus?.clearFocus()
        } else {
            voiceBtn.text = "说话人 · " + voiceLabel()
            threadBtn.text = "线程 · " + threadLabel
            speedText.text = String.format(java.util.Locale.US, "%.2f×", speedValue)
            pitchText.text = String.format(java.util.Locale.US, "%+.2f", pitchValue)
            volumeText.text = dbText(volumeValue)
            if (::frontBtn.isInitialized) frontBtn.text = frontLabel()
            if (::backBtn.isInitialized) backBtn.text = backLabel()
        }
        setStatus("已恢复默认（${frontLabel()} / ${backLabel()} / 默认线程 / 1.00× / 音高 +0.00 / 0 dB）")
    }

    // ---- 保活 / 系统 TTS ------------------------------------------------------

    private fun toggleKeep() {
        val pm = getSystemService(PowerManager::class.java)
        if (keepAliveRunning()) {
            stopService(Intent(this, KeepAliveService::class.java))
            Engine.Settings.setKeepalive(this, false)
            setStatus("保活已关闭")
            refreshKeep()
            ui.postDelayed({ refreshKeep() }, 300)
            return
        }
        if (Build.VERSION.SDK_INT >= 33 &&
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), 77)
        }
        if (!pm.isIgnoringBatteryOptimizations(packageName)) {
            val ok = runCatching {
                startActivity(
                    Intent(
                        Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS,
                        Uri.parse("package:$packageName"),
                    )
                )
            }
            if (ok.isFailure) {
                runCatching {
                    startActivity(Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS))
                }
            }
        }
        runCatching { startForegroundService(Intent(this, KeepAliveService::class.java)) }
        Engine.Settings.setKeepalive(this, true)
        setStatus("保活已开启")
        // 点击立即给反馈；服务真正起来后再按真实运行态校正一次。
        keepTitle.text = "保活 · 运行中"
        ui.postDelayed({ refreshKeep() }, 300)
    }

    private fun openTtsSettings() {
        val tries = listOf(
            Intent("com.android.settings.TTS_SETTINGS"),
            Intent().setComponent(
                android.content.ComponentName(
                    "com.android.settings",
                    "com.android.settings.Settings\$TextToSpeechSettingsActivity",
                )
            ),
            Intent(Settings.ACTION_SETTINGS),
        )
        for (i in tries) {
            if (runCatching { startActivity(i) }.isSuccess) return
        }
        setStatus("打不开系统语音设置")
    }

    private fun versionName(): String = runCatching {
        @Suppress("DEPRECATION")
        val pi = packageManager.getPackageInfo(packageName, 0)
        pi.versionName ?: "0.0.8"
    }.getOrDefault("0.0.4")

    private fun outDir(): File =
        (getExternalFilesDir(null) ?: File(filesDir, "out")).apply { if (!exists()) mkdirs() }

    private fun log(line: String) {
        val msg = line.trimEnd()
        Log.i(tag, "cli: $msg")
        val update = {
            if (msg.isEmpty()) {
                if (logText.isNotEmpty() && !logText.endsWith("\n")) logText += "\n"
            } else {
                logText = if (logText.isEmpty()) msg else "$logText\n$msg"
            }
            if (::logView.isInitialized) {
                logView.text = renderAnsi(logText)
                if (::logScroll.isInitialized) {
                    logScroll.fullScroll(View.FOCUS_DOWN)
                    logScroll.scrollTo(0, logScroll.getChildAt(0)?.height ?: 0)
                }
            }
        }
        // 点击回调本来就在 UI 线程：直接更新，避免 post 到下一帧才反应；
        // 后台合成线程仍 post 回 UI 线程。
        if (android.os.Looper.myLooper() == android.os.Looper.getMainLooper()) update()
        else ui.post(update)
    }

    /** 把 CLI 尾部输出的 ANSI SGR 反色（\x1b[7m … \x1b[0m）渲染为 TextView 反色 span。 */
    private fun renderAnsi(src: String): CharSequence {
        if (!src.contains('\u001b')) return src
        val sb = SpannableStringBuilder()
        fun applyRev(start: Int, end: Int) {
            if (start >= end) return
            sb.setSpan(BackgroundColorSpan(fg), start, end, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
            sb.setSpan(ForegroundColorSpan(bg), start, end, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        }
        var i = 0
        var revStart = -1
        while (i < src.length) {
            when {
                src.startsWith("\u001b[7m", i) -> {
                    if (revStart >= 0) applyRev(revStart, sb.length)
                    revStart = sb.length
                    i += 4
                }
                src.startsWith("\u001b[0m", i) -> {
                    if (revStart >= 0) {
                        applyRev(revStart, sb.length)
                        revStart = -1
                    }
                    i += 4
                }
                else -> {
                    sb.append(src[i])
                    i += 1
                }
            }
        }
        if (revStart >= 0) applyRev(revStart, sb.length)
        return sb
    }

    /** 两条 CLI 输出之间留空行，避免挤在一起；空行由下一个片段开头负责。 */
    private fun logBlank() = log("")

    private fun settingsLine(voice: String, threads: Int, speed: Float,
                             pitch: Float, volumeDb: Int): String {
        val threadText = if (threads <= 0) "默认" else threads.toString()
        return "说话人 $voice · 线程 $threadText · 语速 %s · 音高 %s · 音量 %s".format(
            java.util.Locale.US,
            String.format(java.util.Locale.US, "%.2f×", speed),
            String.format(java.util.Locale.US, "%+.2f", pitch),
            dbText(volumeDb),
        )
    }

    private fun statsLine(audio: Double, ms: Long): String {
        val msf = ms.toDouble()
        val rtf = if (audio > 0.0) (msf / 1000.0) / audio else 0.0
        val realtime = if (msf > 0.0) audio * 1000.0 / msf else 0.0
        return String.format(java.util.Locale.US,
            "%.2fs · %d ms · RTF %.3f · 实时率 %.2f×", audio, ms, rtf, realtime)
    }

    // ---- A/B（文本与参数都只用主页设置）---------------------------------------

    private fun refreshAbControls() {
        if (!::ttsSelName.isInitialized) return
        ttsSelName.text = letterBreak(sysEngineLabel())
    }

    private fun switchSysEngine(delta: Int = 1) {
        val engines = availableSysEngines()
        if (engines.isEmpty()) {
            log("系统里没有可用的 TTS 引擎")
            sysEngine = null
            refreshAbControls()
            return
        }
        val curIdx = sysEngine?.let { engines.indexOf(it) } ?: -1
        val base = if (curIdx >= 0) curIdx else 0
        val nextIdx = ((base + delta) % engines.size + engines.size) % engines.size
        val picked = engines[nextIdx]
        sysEngineIdx = nextIdx
        if (::ttsSelName.isInitialized) ttsSelName.text = letterBreak(picked)
        withTts(picked) {
            log("当前 TTS 切换为：$picked")
            refreshAbControls()
        }
    }

    private fun stopAb(msg: String?) {
        abAbort = true
        Native.cancel()
        runCatching {
            abTrack?.let { t ->
                t.pause()
                t.flush()
                t.stop()
                t.release()
            }
        }
        abTrack = null
        runCatching { sysTts?.stop() }
        abWhich = null
        if (msg != null) {
            logBlank()
            log(msg)
        }
    }

    private fun toggleAb(which: String) {
        if (abWhich == which) {
            stopAb("已停止播放")
            return
        }
        stopAb(null)
        if (Player.isPlaying) Player.stop()
        abWhich = which
        if (which == "ours") abOurs() else abSys()
    }

    private fun playStoppable(pcm: FloatArray) {
        val t = android.media.AudioTrack.Builder()
            .setAudioAttributes(
                android.media.AudioAttributes.Builder()
                    .setUsage(android.media.AudioAttributes.USAGE_MEDIA)
                    .setContentType(android.media.AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build()
            )
            .setAudioFormat(
                android.media.AudioFormat.Builder()
                    .setEncoding(android.media.AudioFormat.ENCODING_PCM_FLOAT)
                    .setSampleRate(SR)
                    .setChannelMask(android.media.AudioFormat.CHANNEL_OUT_MONO)
                    .build()
            )
            .setTransferMode(android.media.AudioTrack.MODE_STATIC)
            .setBufferSizeInBytes(pcm.size * 4)
            .build()
        abTrack = t
        if (abAbort) {
            runCatching { t.release() }
            abTrack = null
            return
        }
        t.write(pcm, 0, pcm.size, android.media.AudioTrack.WRITE_BLOCKING)
        t.play()
        val total = pcm.size * 1000L / SR + 100
        var slept = 0L
        while (slept < total && !abAbort) {
            Thread.sleep(20)
            slept += 20
        }
        runCatching { t.stop(); t.release() }
        if (abTrack === t) abTrack = null
    }

    private fun logEngineDebug(h: Long, text: String) {
        val info = Engine.debugText(h, text).trim()
        if (info.isNotEmpty()) info.lines().forEach { log(it) }
    }

    private fun abOurs() {
        logBlank()
        val text = edit.text.toString().trim()
        if (text.isEmpty()) {
            abWhich = null
            return log("当前应用：文本为空")
        }
        abAbort = false
        val settings = Engine.Settings
        val speed = settings.speed(this)
        val pitch = settings.pitch(this)
        val voiceName = settings.voice(this)
        val threads = settings.threads(this)
        val volumeDb = settings.volume(this)
        log(settingsLine(voiceName, threads, speed, pitch, volumeDb))
        Thread {
            val h = Engine.get(this)
            if (h == 0L) {
                log("模型加载失败")
                return@Thread
            }
            Native.setThreads(threads)
            logEngineDebug(h, text)
            val lang = if (text.any { it.code in 0x4E00..0x9FFF }) "zh" else "en"
            val t0 = SystemClock.elapsedRealtime()
            val pcm = Cpu.on(Cpu.allMask) {
                Engine.synth(this, h, text, lang, speed, pitch)
            }
            val ms = SystemClock.elapsedRealtime() - t0
            if (pcm.isEmpty() || abAbort) {
                log("已停止")
                return@Thread
            }
            if (abWhich != "ours") return@Thread
            val audio = pcm.size / SR.toDouble()
            log("\u001b[7m反色\u001b[0m为内置词库干预")
            log("完成：${statsLine(audio, ms)}")
            playStoppable(pcm)
            if (abWhich == "ours") abWhich = null
        }.start()
    }

    private fun abSys() {
        logBlank()
        val text = edit.text.toString().trim()
        if (text.isEmpty()) {
            abWhich = null
            return log("系统 TTS：文本为空")
        }
        val engine = sysEngine ?: run {
            ensureSysEngineSelected()
            sysEngine
        }
        if (engine.isNullOrBlank()) {
            abWhich = null
            return log("没有可用的系统 TTS 引擎")
        }
        log("播放系统 TTS… $engine")
        withTts(engine) { tts ->
            runCatching {
                tts.setSpeechRate(Engine.Settings.speed(this))
                tts.setPitch(2.0.pow(Engine.Settings.pitch(this) / 12.0).toFloat())
                val want = if (text.any { it.code in 0x4E00..0x9FFF }) "zh" else "en"
                tts.voices?.firstOrNull { it.locale.language.lowercase().startsWith(want) }
                    ?.let { tts.voice = it }
            }
            val r = tts.speak(text, TextToSpeech.QUEUE_FLUSH, null, "play-sys")
            if (r != TextToSpeech.SUCCESS) {
                log("  提交失败 ($r)")
                abWhich = null
            }
        }
    }

    // ---- 调试 / CLI -----------------------------------------------------------

    private fun runLine(line: String) {
        val s = line.trim()
        if (s.isEmpty()) return
        val first = s.substringBefore(' ')
        val rest = s.substringAfter(' ', "").trim()
        logBlank()
        try {
            when (first.lowercase(java.util.Locale.ROOT)) {
                "help" -> log(HELP)
                "engines" -> listEngines()
                "voices" -> listVoices(kv(rest)["engine"])
                "synth" -> directSynth(rest)
                "sys", "say" -> systemSynth(rest, if (first == "say") null else (kv(rest)["engine"] ?: sysEngine))
                "bench" -> bench(rest)
                "reset" -> reset()
                "ls" -> listFiles()
                "rm" -> {
                    val name = rest.trim()
                    val f = File(outDir(), name)
                    log(if (f.delete()) "已删除 $name" else "删除失败 $name")
                }
                else -> log("未知命令：$first（help 看用法）")
            }
        } catch (t: Throwable) {
            log("错误：${t.message ?: t.javaClass.simpleName}")
        }
    }

    private fun kv(line: String): Map<String, String> =
        Regex("(\\w+)=([^\\s]+)").findAll(line).associate { it.groupValues[1] to it.groupValues[2] }

    private fun body(line: String): String = line.replace(Regex("\\b\\w+=\\S+\\b"), "").trim()

    private fun listEngines() {
        val engines = availableSysEngines()
        log("可用系统 TTS 引擎（已剔除本 App）：")
        if (engines.isEmpty()) log("  （无）")
        for (pkg in engines) log("  $pkg")
    }

    private fun listVoices(engine: String?) {
        withTts(engine) { tts ->
            val vs = runCatching { tts.voices }.getOrNull().orEmpty()
            log("音色 ${vs.size} 个（engine=${sysEngine ?: "默认"}）：")
            for (v in vs) log("  ${v.name}  ${v.locale}  ${v.quality}")
        }
    }

    /** 本 App 合成只读主页设置，命令行不允许覆盖语速/音高/音色。 */
    private fun directSynth(rest: String) {
        val text = body(rest)
        if (text.isEmpty()) return log("用法：synth <文本> [lang=zh|en] [out=名字]")
        val a = kv(rest)
        val lang = a["lang"] ?: if (text.any { it.code in 0x4E00..0x9FFF }) "zh" else "en"
        val settings = Engine.Settings
        val voiceName = settings.voice(this)
        val speed = settings.speed(this)
        val pitch = settings.pitch(this)
        log(settingsLine(voiceName, settings.threads(this), speed, pitch,
                         settings.volume(this)))
        Thread {
            val h = Engine.get(this)
            if (h == 0L) {
                log("模型加载失败")
                return@Thread
            }
            Native.setThreads(settings.threads(this))
            logEngineDebug(h, text)
            // RTF 只统计本体合成（不含首次模型加载/解压与调试分词）。
            val t0 = SystemClock.elapsedRealtime()
            val pcm = Cpu.on(Cpu.allMask) { Engine.synth(this, h, text, lang, speed, pitch) }
            val ms = SystemClock.elapsedRealtime() - t0
            if (pcm.isEmpty()) {
                log("合成失败")
                return@Thread
            }
            val f = File(outDir(), (a["out"] ?: "synth") + ".wav")
            Wav.write(f, pcm)
            val sec = pcm.size / SR.toDouble()
            log("\u001b[7m反色\u001b[0m为内置词库干预")
            log("完成：${f.name} · ${statsLine(sec, ms)}")
        }.start()
    }

    private fun systemSynth(rest: String, engine: String?) {
        val text = body(rest)
        if (text.isEmpty()) return log("用法：sys <文本> [engine=包名] [out=名字] [raw=1]")
        val a = kv(rest)
        val raw = a["raw"] == "1"
        withTts(engine) { tts ->
            if (!raw) {
                runCatching {
                    tts.setSpeechRate(Engine.Settings.speed(this))
                    tts.setPitch(2.0.pow(Engine.Settings.pitch(this) / 12.0).toFloat())
                }
            }
            val f = File(outDir(), (a["out"] ?: "sys") + ".wav")
            if (f.exists()) f.delete()
            val id = "sys-" + System.currentTimeMillis()
            val r = tts.synthesizeToFile(text, Bundle(), f, id)
            if (r == TextToSpeech.SUCCESS) {
                log("系统 TTS：${sysEngine ?: "默认"} · raw=$raw -> ${f.name}（已提交）")
            } else {
                log("系统 TTS 提交失败：$r")
            }
        }
    }

    private fun bench(rest: String) {
        val text = body(rest)
        if (text.isEmpty()) return log("用法：bench <文本> [loops=10]")
        val a = kv(rest)
        val settings = Engine.Settings
        Bench.run(
            this, text,
            settings.threads(this),
            (a["loops"]?.toIntOrNull() ?: 10).coerceAtLeast(1),
            false, 0L, 0L, null, settings.speed(this), settings.pitch(this),
            settings.light(this), settings.volume(this), settings.voice(this),
        )
        log("跑分已提交（结果看 logcat：adb logcat -s aultts | grep RESULT）")
    }

    private fun listFiles() {
        val fs = outDir().listFiles()?.sortedBy { it.name }.orEmpty()
        log("wav 目录：${outDir().absolutePath}")
        for (f in fs) log("  ${f.name}  ${f.length()} B")
    }

    private fun withTts(engine: String?, block: (TextToSpeech) -> Unit) {
        val e = engine?.takeIf { it.isNotBlank() }
        val cur = sysTts
        if (cur != null && sysEngine == e) return block(cur)
        cur?.shutdown()
        sysTts = null
        sysEngine = e
        pending = { sysTts?.let(block) }
        log("初始化系统 TTS：${e ?: "默认"}")
        sysTts = if (e != null) {
            TextToSpeech(this, { st -> onTtsInit(st) }, e)
        } else {
            TextToSpeech(this, { st -> onTtsInit(st) })
        }
    }

    private fun onTtsInit(status: Int) {
        val p = pending
        pending = null
        if (status != TextToSpeech.SUCCESS) return log("系统 TTS 初始化失败")
        sysTts?.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
            override fun onStart(utteranceId: String?) {}
            override fun onDone(utteranceId: String?) {
                if (utteranceId == "play-sys" && abWhich == "sys") abWhich = null
            }
            @Deprecated("Deprecated in Java")
            override fun onError(utteranceId: String?) = log("系统 TTS 播放失败")
        })
        p?.invoke()
    }

    companion object {
        private const val PROJECT_URL = "https://github.com/a2heng/aultts"
        private val HELP = """
help                                  显示帮助
engines                               系统 TTS 引擎列表
voices [engine=包名]                  系统音色列表
synth <文本> [lang=] [out=]           本 App 合成并保存 wav
sys <文本> [engine=] [out=] [raw=1]   系统 TTS 合成并保存 wav
say <文本>                            同 sys，使用默认引擎
bench <文本> [loops=10]               RTF 跑分（结果看 logcat）
ls / rm <文件>                        查看 / 删除 wav
wav 目录：/sdcard/Android/data/com.a2heng.tts/files/
        """.trim()
    }

}

/** 16-bit 单声道 24 kHz WAV。 */
object Wav {
    const val SR = 24000
    private fun DataOutputStream.le32(v: Int) {
        write(v and 0xFF); write((v shr 8) and 0xFF); write((v shr 16) and 0xFF); write((v shr 24) and 0xFF)
    }
    private fun DataOutputStream.le16(v: Int) {
        write(v and 0xFF); write((v shr 8) and 0xFF)
    }
    fun write(f: File, pcm: FloatArray) {
        DataOutputStream(FileOutputStream(f).buffered()).use { o ->
            o.writeBytes("RIFF")
            o.le32(36 + pcm.size * 2)
            o.writeBytes("WAVEfmt ")
            o.le32(16)
            o.le16(1)
            o.le16(1)
            o.le32(SR)
            o.le32(SR * 2)
            o.le16(2)
            o.le16(16)
            o.writeBytes("data")
            o.le32(pcm.size * 2)
            for (v in pcm) {
                val s = (v * 32767f).toInt().coerceIn(-32768, 32767)
                o.le16(s)
            }
        }
    }
}

/** 跨组件（MainActivity 与系统 TtsService）共享的调试 CLI 输出桥。 */
object CliLog {
    @Volatile var sink: ((String) -> Unit)? = null
    fun emit(line: String) {
        val s = sink
        if (s != null) s(line) else Log.i("aultts", "cli: $line")
    }
}

object AppContextHolder {
    @Volatile var ctx: android.content.Context? = null
}
