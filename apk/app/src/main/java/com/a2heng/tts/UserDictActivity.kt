package com.a2heng.tts

import android.app.Dialog
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Typeface
import android.graphics.drawable.ColorDrawable
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.text.InputType
import android.text.Editable
import android.text.TextUtils
import android.text.TextWatcher
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.view.WindowInsets
import android.view.WindowInsetsController
import android.view.WindowManager
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.time.LocalDateTime
import java.time.format.DateTimeFormatter

/**
 * App 内的用户补充词典：
 * Excel 网格风格；左边输入词、右边输入词典读音；使用页面底部 App 自带键盘，
 * 不调起系统输入法。保存后即时刷新运行时读音覆盖。
 */
class UserDictActivity : ComponentActivity() {
    private var dark = true
    private val bg: Int get() = if (dark) Color.BLACK else Color.WHITE
    private val fg: Int get() = if (dark) Color.WHITE else Color.BLACK
    private val dim: Int get() = if (dark) 0xFFB0B0B0.toInt() else 0xFF444444.toInt()
    private val line: Int get() = if (dark) 0xFF555555.toInt() else 0xFF999999.toInt()
    private val headBg: Int get() = if (dark) 0xFF1C1C1C.toInt() else 0xFFE9E9E9.toInt()

    private val entries = LinkedHashMap<String, String>()
    private var pinyinChars: Map<String, List<String>> = emptyMap()

    private val importLauncher =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            if (uri != null) importDict(uri)
        }
    private val exportLauncher =
        registerForActivityResult(
            ActivityResultContracts.CreateDocument("text/tab-separated-values")
        ) { uri ->
            if (uri != null) exportDict(uri)
        }

    private val LIST_PAGE_SIZE = 8
    private val CAND_PAGE_SIZE = 8
    private var listPage = 0
    private var candPage = 0
    private var candList: List<String> = emptyList()

    private lateinit var tableHost: LinearLayout
    private lateinit var pagerBar: LinearLayout
    private lateinit var statusView: TextView
    private lateinit var kbHost: LinearLayout
    private lateinit var keyBox: LinearLayout
    private lateinit var bufView: TextView
    private lateinit var candBar: LinearLayout
    private lateinit var candSep: View
    private lateinit var candCells: List<TextView>
    private lateinit var candPrev: TextView
    private lateinit var candNext: TextView
    private lateinit var digitBar: LinearLayout
    private lateinit var digitSep: View
    private lateinit var spaceBar: LinearLayout
    private lateinit var spaceSep: View
    private var wordEdit: EditText? = null
    private var readEdit: EditText? = null
    private var activeField: EditText? = null
    private var mode = "word"          // "word" | "read"
    private var wordBuf = ""
    private var autoSeq = 0
    private var autoReading = ""
    private var suppressWordWatch = false
    private var shiftOn = false
    private var symOn = false

    private val gutterW get() = dp(24)
    // 3 列权重 A/B/C = 1.3/1.9/0.8，总 4
    private val colCuts = listOf(1.3f / 4f, 3.2f / 4f)
    private val colWeights = listOf(1.3f, 1.9f, 0.8f)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        dark = Engine.Settings.dark(this)
        loadEntries()
        loadPinyinChars()
        setContentView(buildRoot())
        configureWindow()
        refreshTable()
        setStatus(entriesStatus())
        overridePendingTransition(0, 0)
    }

    private fun dp(v: Int) = (v * resources.displayMetrics.density).toInt()

    private fun configureWindow() {
        window.setSoftInputMode(
            WindowManager.LayoutParams.SOFT_INPUT_STATE_ALWAYS_HIDDEN or
                WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE
        )
        window.statusBarColor = bg
        window.navigationBarColor = bg
        window.setBackgroundDrawable(ColorDrawable(bg))
        if (Build.VERSION.SDK_INT >= 30) {
            window.setDecorFitsSystemWindows(false)
            val light = WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS or
                WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS
            window.insetsController?.setSystemBarsAppearance(if (dark) 0 else light, light)
        } else {
            @Suppress("DEPRECATION")
            window.decorView.systemUiVisibility =
                if (dark) 0 else View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR
        }
    }

    private fun border(fill: Int = bg): GradientDrawable =
        GradientDrawable().apply {
            setColor(fill)
            setStroke(dp(1), line)
        }

    private fun circleBackground(fill: Int = headBg): GradientDrawable =
        GradientDrawable().apply {
            shape = GradientDrawable.OVAL
            setColor(fill)
            setStroke(dp(1), line)
        }

    private fun entriesStatus(): String {
        val regs = entries.keys.count { UserDictCodec.isRegex(it) }
        val extra = if (regs > 0) "，其中正则 $regs 条" else ""
        return "用户词典：${entries.size} 条$extra（同名词会覆盖内置词条）"
    }

    /** 说明框里的模板“复制”：一键写入词典并保存、跳到最后页显示。 */
    private fun addTemplate(w: String, r: String) {
        val existed = entries.containsKey(w)
        entries[w] = r
        if (!saveEntries()) return
        listPage = maxListPage()
        autoReading = ""
        autoSeq++
        refreshTable()
        setStatus(
            if (existed) "已用模板更新：$w → $r（共 ${entries.size} 条）"
            else "已添加模板：$w → $r（共 ${entries.size} 条，可在表格中修改/删除）"
        )
    }

    /** 圆形问号“?”按钮点击后的紧凑说明框：精确词 + 新手正则样式 + 规则。 */
    private fun showHelpDialog() {
        val dialog = Dialog(this)
        val panel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackground(GradientDrawable().apply {
                setColor(bg)
                setStroke(dp(1), line)
                cornerRadius = dp(10).toFloat()
            })
            setPadding(dp(14), dp(10), dp(14), dp(10))
        }
        val header = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        header.addView(TextView(this).apply {
            text = "词典与正则说明"
            textSize = 14f
            typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
            setTextColor(fg)
            includeFontPadding = false
        }, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        header.addView(TextView(this).apply {
            text = "关闭"
            textSize = 12f
            typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
            setTextColor(fg)
            gravity = Gravity.CENTER
            includeFontPadding = false
            setPadding(dp(10), dp(4), dp(10), dp(4))
            setBackground(border(headBg))
            setOnClickListener { dialog.dismiss() }
        }, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT))
        panel.addView(header, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))

        val body = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }

        fun heading(text: String) {
            body.addView(TextView(this).apply {
                this.text = text
                textSize = 12f
                typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
                setTextColor(fg)
                includeFontPadding = false
                setPadding(0, dp(6), 0, dp(2))
            }, LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))
        }

        fun para(text: String, bold: Boolean = false) {
            body.addView(TextView(this).apply {
                this.text = text
                textSize = 11.5f
                typeface = Typeface.create(
                    Typeface.MONOSPACE,
                    if (bold) Typeface.BOLD else Typeface.NORMAL
                )
                setTextColor(if (bold) fg else dim)
                includeFontPadding = false
                setLineSpacing(dp(1).toFloat(), 1f)
                setPadding(0, dp(1), 0, dp(1))
            }, LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))
        }

        fun templateRow(key: String, reading: String, desc: String) {
            val row = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                setBackgroundColor(headBg)
                setPadding(dp(6), dp(4), dp(4), dp(4))
            }
            val textCol = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
            textCol.addView(TextView(this).apply {
                text = "$key → $reading"
                textSize = 11.5f
                typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
                setTextColor(fg)
                includeFontPadding = false
                setLineSpacing(dp(1).toFloat(), 1f)
            }, LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))
            textCol.addView(TextView(this).apply {
                text = desc
                textSize = 10.5f
                typeface = Typeface.MONOSPACE
                setTextColor(dim)
                includeFontPadding = false
                setLineSpacing(dp(1).toFloat(), 1f)
                setPadding(0, dp(1), 0, 0)
            }, LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))
            row.addView(textCol, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
            row.addView(TextView(this).apply {
                text = "复制"
                textSize = 11.5f
                typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
                setTextColor(fg)
                gravity = Gravity.CENTER
                includeFontPadding = false
                setPadding(dp(9), dp(6), dp(9), dp(6))
                setBackground(border(bg))
                contentDescription = "复制模板并加入词典 $key → $reading"
                setOnClickListener {
                    addTemplate(key, reading)
                    dialog.dismiss()
                }
            }, LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                leftMargin = dp(6)
            })
            body.addView(row, LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(2)
                bottomMargin = dp(2)
            })
        }

        heading("1. 精确词（最常用）")
        para("左边写一个词，右边写每个字的拼音；音节之间用空格分开。点“复制”会直接把模板加入词典，之后可在表格里改/删。")
        templateRow("一行", "yi1 hang2", "2 个字 = 2 个音节；和内置词典同名词时以这里为准")
        para("保存后立即生效。")

        heading("2. 正则模板（点右侧“复制”直接加入词典，再改一改就是自己的效果）")
        para("词里带 [ ] ( ) ? * + | . \\ 等符号时按正则处理；纯汉字仍按精确词。")
        para("词条在整个句子里按任意位置匹配（句首/句中/句尾均可），不需要匹配整句；只改命中的字，句中其他字保持原读音。")
        para("正则也会自动补全：普通字和字表填模型读音；左侧通配符（. / .*? 等）在右侧按同样符号同步占位，表示该处保留模型原读音。")
        templateRow("[帐账]户", "zhang4 hu4", "[ ] 里任选 1 个字 → 句中只改 帐户/账户 两个字")
        templateRow("帐户|账户", "zhang4 hu4", "| 表示“或” → 两个词都改读 zhang4 hu4")
        templateRow("的|地|得", "de5", "| 可串多个候选（不只 2 个）→ 三个字都读 de5")
        templateRow("(帐户|账户)", "zhang4 hu4", "( ) 用来分组，配合 | 表示“或”")
        templateRow("一行.字", "yi1 hang2 . zi4", "句中匹配“一行 + 任意 1 字 + 字”；右侧 . 同步占位，中间字保留原读音")
        templateRow("一行.*?字", "yi1 hang2 .*? zi4", "中间任意多个字保留原读音；.*? 非贪婪，匹配到第一个“字”为止")
        templateRow("[的地得]", "de5", "括号里任意 1 个字都读 de5（轻声）")
        templateRow("[在再]", "zai4", "在/再 都读 zai4；可把字表换成你要的字")
        para("注意：不要写 .户 → zhang4 hu4 来代表“帐户/账户”，那会把任意 X户 都强行读成 zhang4 hu4（连门户/户口都改错）；要限定字请用 [帐账]户 或 帐户|账户。")

        heading("3. 标准正则速查（任意 / 多个 / 或）")
        para("· . = 任意 1 个字；... = 任意 3 个字；.* = 任意多个字；.*? = 任意多个字（非贪婪，句中匹配到第一个后缀为止）；+ = 至少 1 个；? = 可有可无。")
        para("· 右侧同步占位：左侧 . 对应右侧 .，左侧 .*? 对应右侧 .*?，表示该位置保留模型原读音；也可写 * 作为该位置占位。例：一行.字 → yi1 hang2 . zi4（句中任意位置匹配，只改一行/字，中间字读音不变）。")
        para("· 若在通配位置写具体拼音（如 .户 → zhang4 hu4），任意匹配字都会被强制改读；只想限定「帐户/账户」请写 [帐账]户 或 帐户|账户。")
        para("· | 表示“或”（竖线，不是斜杠 /），可串多个候选：的|地|得 都读 de5；多个字分组写 (帐户|账户)。含 | 或分组时按整段匹配字数填拼音。")
        para("· [甲乙] 任选 1 个；[^甲] 任意 1 个不是甲的字；{2} 重复 2 次；{1,3} 重复 1~3 次。")
        para("· \\ 转义特殊符号（如 \\. 只匹配点号）；^ $ 是整句首尾锚点，这里会自动从每个字开始匹配，一般不用写。")
        para("· 通配占位要求左侧是简单正则（字/字表/./量词，不含 | 或分组），左右的字项数对齐；纯拼音完整读音仍按实际匹配字数=音节数。")

        heading("4. 校验与规则")
        para("· 读音：小写字母 + 声调 1-5（5=轻声），如 zhang4 hu4。")
        para("· 普通精确词：音节数 = 字数；完整读音正则：音节数 = 实际匹配字数；通配占位正则：右侧项数 = 左侧字项数（. / * 占位不算拼音音节）。")
        para("· 同一位置优先匹配更长的词；一样长时：用户精确词 > 用户正则 > 内置词典。")
        para("· 保存后立即刷新到合成引擎；同名词条会覆盖旧条目。")
        para("· 导入/导出 TSV：每行 词或正则<TAB>读音；# 开头为注释。")
        para("· 键盘顶部“符”键输入正则/占位符号；右侧读音框也可输入 . / * 占位，点“abc”返回拼音键盘。")

        val scroll = ScrollView(this).apply {
            isVerticalScrollBarEnabled = false
            addView(body, ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))
        }
        panel.addView(scroll, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))

        dialog.setContentView(panel)
        dialog.window?.setBackgroundDrawable(ColorDrawable(Color.TRANSPARENT))
        dialog.setCanceledOnTouchOutside(true)
        dialog.show()
        dialog.window?.setLayout(
            (resources.displayMetrics.widthPixels * 0.92f).toInt(),
            ViewGroup.LayoutParams.WRAP_CONTENT
        )
    }

    private fun label(text: String, size: Float = 13f, bold: Boolean = false): TextView =
        TextView(this).apply {
            this.text = text
            setTextColor(if (bold) fg else dim)
            textSize = size
            typeface = if (bold) Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
            else Typeface.MONOSPACE
            includeFontPadding = false
            gravity = Gravity.CENTER_VERTICAL
        }

    private fun finishNoAnim() {
        finish()
        overridePendingTransition(0, 0)
    }

    @Deprecated("Deprecated in Java")
    override fun onBackPressed() {
        finishNoAnim()
    }

    private fun userGateFile(): File = Engine.userGateFile(this)

    private fun loadEntries() {
        entries.clear()
        listPage = 0
        val f = userGateFile()
        if (!f.isFile) return
        runCatching {
            f.readLines(Charsets.UTF_8).forEach { raw ->
                val s = raw.trim()
                if (s.isEmpty() || s.startsWith("#")) return@forEach
                val c = raw.trimEnd('\n').split('\t')
                if (c.size < 2) return@forEach
                val w = c[0].trim()
                val r = normReading(c[1])
                if (w.isNotEmpty() && r.isNotEmpty()) entries[w] = r
            }
        }
    }

    private fun normReading(s: String): String = UserDictCodec.normalizeReading(s)

    private fun saveEntries(): Boolean = runCatching {
        val body = UserDictCodec.format(entries)
        val f = userGateFile()
        val tmp = File(f.parentFile, f.name + ".tmp")
        tmp.writeText(body, Charsets.UTF_8)
        if (!tmp.renameTo(f)) {
            f.writeText(body, Charsets.UTF_8)
            tmp.delete()
        }
        Engine.refreshUserGate(this)
        true
    }.getOrElse {
        setStatus("保存失败：${it.message ?: it.javaClass.simpleName}")
        false
    }

    private fun setStatus(s: String) {
        if (::statusView.isInitialized) statusView.text = s
    }

    private fun defaultExportName(): String =
        "aultts_user_dict_" +
            LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyyMMdd_HH_mm_ss")) + ".tsv"

    private fun readUtf8Limited(input: InputStream, maxBytes: Int): String {
        val out = ByteArrayOutputStream()
        val buf = ByteArray(8192)
        var total = 0
        while (true) {
            val n = input.read(buf)
            if (n < 0) break
            total += n
            if (total > maxBytes) throw IOException("文件超过 2 MB 上限")
            out.write(buf, 0, n)
        }
        return out.toString(Charsets.UTF_8.name())
    }

    private fun importDict(uri: Uri) {
        setStatus("正在读取词典文件…")
        Thread {
            val result = runCatching {
                val text = contentResolver.openInputStream(uri)?.use { input ->
                    readUtf8Limited(input, UserDictCodec.MAX_IMPORT_BYTES)
                } ?: throw IOException("无法打开所选文件")
                UserDictCodec.parse(text)
            }
            runOnUiThread {
                if (isFinishing || isDestroyed) return@runOnUiThread
                result.fold(
                    onSuccess = { parsedRes ->
                        when (parsedRes) {
                            is UserDictCodec.ParseResult.Fail ->
                                setStatus("导入失败：${parsedRes.message}")
                            is UserDictCodec.ParseResult.Ok ->
                                applyImport(parsedRes.parsed)
                        }
                    },
                    onFailure = { e ->
                        setStatus("导入失败：${e.message ?: e.javaClass.simpleName}")
                    }
                )
            }
        }.start()
    }

    private fun applyImport(parsed: UserDictCodec.Parsed) {
        val before = LinkedHashMap(entries)
        var added = 0
        var overwritten = 0
        for ((w, r) in parsed.entries) {
            if (before.containsKey(w)) overwritten++ else added++
            entries[w] = r
        }
        if (!saveEntries()) {
            entries.clear()
            entries.putAll(before)
            refreshTable()
            return
        }
        listPage = 0
        autoSeq++
        autoReading = ""
        suppressWordWatch = true
        wordEdit?.setText("")
        readEdit?.setText("")
        suppressWordWatch = false
        refreshTable()
        val dup = if (parsed.duplicateLines > 0)
            "，文件内重复 ${parsed.duplicateLines} 行取最后一条" else ""
        setStatus(
            "已导入 ${parsed.entries.size} 条：新增 $added，覆盖 $overwritten，" +
                "当前共 ${entries.size} 条$dup"
        )
    }

    private fun exportDict(uri: Uri) {
        if (entries.isEmpty()) {
            setStatus("词典为空，无可导出")
            return
        }
        val body = UserDictCodec.format(entries)
        val count = entries.size
        setStatus("正在导出词典…")
        Thread {
            val err = runCatching {
                contentResolver.openOutputStream(uri, "wt")?.use { out ->
                    out.write(body.toByteArray(Charsets.UTF_8))
                } ?: throw IOException("无法写入所选文件")
            }.exceptionOrNull()
            val name = uri.lastPathSegment?.substringAfterLast('/') ?: "用户词典.tsv"
            runOnUiThread {
                if (isFinishing || isDestroyed) return@runOnUiThread
                if (err != null) {
                    setStatus("导出失败：${err.message ?: err.javaClass.simpleName}")
                } else {
                    setStatus("已导出 $count 条：$name")
                }
            }
        }.start()
    }

    // ---- 内置输入法：常见拼音→汉字候选表（来自规范字表） ----
    private fun loadPinyinChars() {
        val map = LinkedHashMap<String, List<String>>()
        runCatching {
            assets.open("zh_pinyin_candidates.tsv").bufferedReader().useLines { lines ->
                lines.forEach { raw ->
                    val s = raw.trim()
                    if (s.isEmpty() || s.startsWith("#")) return@forEach
                    val c = raw.trimEnd('\n').split('\t')
                    if (c.size < 2) return@forEach
                    val base = c[0].trim().lowercase()
                    val chars = c[1].trim()
                    if (base.isNotEmpty() && chars.isNotEmpty()) {
                        map[base] = chars.map { it.toString() }
                    }
                }
            }
        }
        pinyinChars = map
    }

    // ---- Excel 风格界面 -------------------------------------------------------
    private inner class SheetRow(
        ctx: android.content.Context,
        private val gutterWidth: Int,
        private val cuts: List<Float>,
    ) : LinearLayout(ctx) {
        override fun dispatchDraw(canvas: Canvas) {
            super.dispatchDraw(canvas)
            val stroke = dp(1).toFloat()
            val paint = Paint().apply {
                color = line
                strokeWidth = stroke
            }
            val contentLeft = paddingLeft.toFloat() + gutterWidth
            val contentW = (width - paddingLeft - paddingRight - gutterWidth).toFloat()
            for (c in cuts) {
                val x = contentLeft + contentW * c
                canvas.drawLine(x, 0f, x, height.toFloat(), paint)
            }
        }
    }

    /**
     * 跨列网格行：按 10 列等宽（与 addKeyRow/candidate 行的 1dp 竖线完全同坐标）
     * 放置合并单元格，用于顶部状态 + 自动补全(2列) + 清空(1列)。
     */
    private inner class SpanRow(
        ctx: android.content.Context,
        private val spans: List<Int>,
    ) : ViewGroup(ctx) {
        init {
            setWillNotDraw(false)
        }

        private fun cuts(w: Int): FloatArray {
            val d = dp(1).toFloat()
            val c = (w - 9 * d) / 10f
            return FloatArray(11) { k ->
                when (k) {
                    0 -> 0f
                    10 -> w.toFloat()
                    else -> k * (c + d)
                }
            }
        }

        override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
            val w = MeasureSpec.getSize(widthMeasureSpec)
            val h = MeasureSpec.getSize(heightMeasureSpec)
            setMeasuredDimension(w, h)
            val x = cuts(w)
            var col = 0
            for (i in 0 until childCount) {
                val s = spans[i]
                val cl = x[col].toInt()
                val cr = x[col + s].toInt()
                getChildAt(i).measure(
                    MeasureSpec.makeMeasureSpec(cr - cl, MeasureSpec.EXACTLY),
                    MeasureSpec.makeMeasureSpec(h, MeasureSpec.EXACTLY)
                )
                col += s
            }
        }

        override fun onLayout(changed: Boolean, l: Int, t: Int, r: Int, b: Int) {
            val w = r - l
            val h = b - t
            val x = cuts(w)
            var col = 0
            for (i in 0 until childCount) {
                val s = spans[i]
                val cl = x[col].toInt()
                val cr = x[col + s].toInt()
                getChildAt(i).layout(l + cl, t, l + cr, t + h)
                col += s
            }
        }

        override fun dispatchDraw(canvas: Canvas) {
            super.dispatchDraw(canvas)
            val x = cuts(width)
            val d = dp(1).toFloat()
            val paint = Paint().apply {
                color = line
                style = Paint.Style.FILL
            }
            var col = 0
            for (i in 0 until spans.size) {
                col += spans[i]
                if (col < 10) {
                    // 与普通键行的 vline 同位置：位于第 col 列右缘的 1dp 竖线。
                    canvas.drawRect(x[col] - d, 0f, x[col], height.toFloat(), paint)
                }
            }
        }
    }

    private fun gutterCell(text: String, bold: Boolean = false): TextView =
        TextView(this).apply {
            this.text = text
            textSize = 10f
            typeface = Typeface.create(
                Typeface.MONOSPACE,
                if (bold) Typeface.BOLD else Typeface.NORMAL
            )
            setTextColor(dim)
            gravity = Gravity.CENTER
            setBackgroundColor(headBg)
            includeFontPadding = false
        }

    private fun textCell(text: String, bold: Boolean = false, alignLeft: Boolean = false): TextView =
        TextView(this).apply {
            this.text = text
            textSize = if (bold) 12f else 13f
            typeface = Typeface.create(
                Typeface.MONOSPACE,
                if (bold) Typeface.BOLD else Typeface.NORMAL
            )
            setTextColor(if (bold) dim else fg)
            gravity = if (alignLeft) Gravity.CENTER_VERTICAL or Gravity.START
            else Gravity.CENTER
            setPadding(dp(7), 0, dp(4), 0)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            setBackgroundColor(if (bold) headBg else bg)
            includeFontPadding = false
        }

    private fun actionCell(text: String, onClick: () -> Unit): TextView =
        TextView(this).apply {
            this.text = text
            textSize = 12f
            typeface = Typeface.MONOSPACE
            setTextColor(fg)
            gravity = Gravity.CENTER
            setBackgroundColor(bg)
            setOnClickListener { onClick() }
            includeFontPadding = false
        }

    private fun addSheetRow(
        table: LinearLayout,
        rowNum: String,
        heightDp: Int,
        cells: List<Pair<View, Float>>,
        header: Boolean = false,
    ) {
        table.addView(View(this).apply { setBackgroundColor(line) },
            LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(1)))
        val row = SheetRow(this, gutterW, colCuts).apply {
            orientation = LinearLayout.HORIZONTAL
            setBackgroundColor(if (header) headBg else bg)
            setPadding(dp(1), 0, dp(1), 0)
        }
        row.addView(gutterCell(rowNum, header),
            LinearLayout.LayoutParams(gutterW, ViewGroup.LayoutParams.MATCH_PARENT))
        cells.forEach { (v, w) ->
            row.addView(v, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, w))
        }
        table.addView(row, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, dp(heightDp)))
    }

    private fun buildRoot(): View {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(bg)
        }

        // 顶部工具栏：与下方分页条/表格同 Excel 网格线，左右边界对齐主页面 8dp
        val titleWrap = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(8), dp(6), dp(8), dp(0))
        }
        val title = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setBackground(border(bg))
            setPadding(dp(1), dp(1), dp(1), dp(1))
        }
        fun titleCell(text: String, bold: Boolean, click: (() -> Unit)?): TextView =
            TextView(this).apply {
                this.text = text
                textSize = if (bold) 14f else 13f
                typeface = Typeface.create(
                    Typeface.MONOSPACE,
                    if (bold) Typeface.BOLD else Typeface.NORMAL
                )
                setTextColor(fg)
                gravity = Gravity.CENTER
                includeFontPadding = false
                maxLines = 1
                setPadding(dp(4), 0, dp(4), 0)
                setBackgroundColor(bg)
                if (click != null) {
                    isClickable = true
                    setOnClickListener { click() }
                }
            }
        fun addTitleCell(v: View, weight: Float = 1f) {
            if (title.childCount > 0) {
                title.addView(View(this).apply { setBackgroundColor(line) },
                    LinearLayout.LayoutParams(dp(1), ViewGroup.LayoutParams.MATCH_PARENT))
            }
            title.addView(v, LinearLayout.LayoutParams(
                0, ViewGroup.LayoutParams.MATCH_PARENT, weight))
        }
        val helpCell = FrameLayout(this).apply {
            setBackgroundColor(bg)
            contentDescription = "词典和正则说明"
            setOnClickListener { showHelpDialog() }
        }
        helpCell.addView(TextView(this).apply {
            text = "?"
            textSize = 12f
            typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
            setTextColor(fg)
            gravity = Gravity.CENTER
            includeFontPadding = false
            setBackground(circleBackground())
        }, FrameLayout.LayoutParams(dp(22), dp(22)).apply {
            gravity = Gravity.CENTER
        })
        addTitleCell(titleCell("用户词典", true, null), 1.35f)
        addTitleCell(helpCell, 0.55f)
        addTitleCell(titleCell("导入", false) {
            importLauncher.launch(arrayOf("text/*", "application/octet-stream"))
        }, 1f)
        addTitleCell(titleCell("导出", false) {
            exportLauncher.launch(defaultExportName())
        }, 1f)
        addTitleCell(titleCell("返回", false) { finishNoAnim() }, 1f)
        titleWrap.addView(title, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, dp(40)))
        root.addView(titleWrap, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))

        val pagerWrap = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(8), dp(6), dp(8), dp(3))
        }
        pagerBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setBackground(border(bg))
            setPadding(dp(1), dp(1), dp(1), dp(1))
        }
        pagerWrap.addView(pagerBar, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, dp(40)))
        root.addView(pagerWrap, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))

        tableHost = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(8), dp(3), dp(8), dp(4))
        }
        root.addView(tableHost, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f))

        statusView = TextView(this).apply {
            textSize = 11f
            typeface = Typeface.MONOSPACE
            setTextColor(dim)
            setPadding(dp(8), dp(3), dp(8), dp(3))
            maxLines = 2
            ellipsize = TextUtils.TruncateAt.END
            setBackgroundColor(bg)
        }
        root.addView(statusView, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))

        kbHost = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(bg)
        }
        val kbWrap = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(8), dp(2), dp(8), dp(6))
        }
        kbWrap.addView(kbHost, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))
        root.addView(kbWrap, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))

        if (Build.VERSION.SDK_INT >= 30) {
            root.setOnApplyWindowInsetsListener { v, insets ->
                val i = insets.getInsets(
                    WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout())
                v.setPadding(i.left, i.top, i.right, i.bottom)
                insets
            }
        }
        return root
    }

    private fun makeInput(fieldMode: String, hint: String): EditText =
        EditText(this).apply {
            setTextColor(fg)
            setHintTextColor(dim)
            this.hint = hint
            textSize = 13f
            typeface = Typeface.MONOSPACE
            background = null
            setPadding(dp(7), 0, dp(4), 0)
            gravity = Gravity.CENTER_VERTICAL
            maxLines = 1
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
            showSoftInputOnFocus = false
            isFocusableInTouchMode = true
            setSelectAllOnFocus(false)
            setSingleLine(true)
            val field = this
            fun activate() {
                if (activeField === field && mode == fieldMode) return
                activeField = field
                mode = fieldMode
                wordBuf = ""
                renderKeyboard()
            }
            // 点击只负责激活字段/切换键盘模式；不要覆盖光标位置。
            // 之前 click 末尾 setSelection(text.length) 会把每次点选光标强制拉回末尾，
            // 导致只能长按拖动才能定位修改声母/中间字符。
            setOnClickListener { activate() }
            setOnFocusChangeListener { _, has ->
                if (has) activate()
            }
            if (fieldMode == "word") {
                field.addTextChangedListener(object : TextWatcher {
                    override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) {}
                    override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) {}
                    override fun afterTextChanged(s: Editable?) {
                        if (!suppressWordWatch && activeField === field) scheduleAutoFill()
                    }
                })
            }
        }

    /** 左侧词输入完成后自动补全右侧读音（可再手改；后台调用模型，丢弃过期结果）。 */
    private fun scheduleAutoFill() {
        val w = wordEdit?.text?.toString()?.trim().orEmpty()
        val seq = ++autoSeq
        val re = readEdit
        if (w.isEmpty()) {
            if (re != null && re.text.toString() == autoReading) {
                re.setText("")
                autoReading = ""
            }
            return
        }
        val isRegex = UserDictCodec.isRegex(w)
        if (!isRegex && (w.length > 16 || w.any { it.code !in 0x4E00..0x9FFF })) return
        Thread {
            val h = Engine.get(this)
            val pred = if (h != 0L) {
                if (isRegex) regexAutoReading(w, h) else Engine.readingHint(h, w)
            } else ""
            runOnUiThread {
                if (seq != autoSeq || isFinishing) return@runOnUiThread
                if (wordEdit?.text?.toString()?.trim() != w) return@runOnUiThread
                val target = readEdit ?: return@runOnUiThread
                val cur = target.text?.toString().orEmpty()
                // 用户已进入右侧读音框准备手改时不抢焦点/不重置光标。
                if (activeField === target && cur.isNotEmpty()) return@runOnUiThread
                if (pred.isEmpty()) {
                    if (cur == autoReading && autoReading.isNotEmpty()) {
                        target.setText("")
                        autoReading = ""
                    }
                    return@runOnUiThread
                }
                if (cur.isEmpty() || cur == autoReading) {
                    target.setText(pred)
                    if (activeField !== target) target.setSelection(pred.length)
                    autoReading = pred
                    setStatus(if (isRegex) "已自动补全正则：$w → $pred（标点已同步，可修改）"
                    else "已自动补全：$w → $pred（可修改后保存）")
                }
            }
        }.start()
    }

    /**
     * 正则自动补全：普通字/字表查模型读音；左侧通配符（. / .*? 等）在右侧
     * 同步写成同形占位（保留模型原读音）；无法确定的单个位置写 *。
     * 含 | / 分组的复杂正则取第一条具体汉字分支补全整段读音。
     */
    private fun regexAutoReading(w: String, h: Long): String {
        val atoms = UserDictCodec.parseSimpleAtoms(w)
        if (atoms != null) {
            val tokens = MutableList(atoms.size) { "*" }
            var i = 0
            while (i < atoms.size) {
                val a = atoms[i]
                if (a.mirror != null) {
                    tokens[i] = a.mirror
                    i++
                    continue
                }
                if (!a.hasQuantifier && a.candidate != null) {
                    val start = i
                    val sb = StringBuilder()
                    while (i < atoms.size) {
                        val b = atoms[i]
                        if (b.mirror == null && !b.hasQuantifier && b.candidate != null) {
                            sb.append(b.candidate)
                            i++
                        } else break
                    }
                    val runLen = i - start
                    val pred = Engine.readingHint(h, sb.toString()).trim()
                    val syls = pred.split(Regex("\\s+")).filter { it.isNotEmpty() }
                    if (syls.size == runLen) {
                        for (k in 0 until runLen) tokens[start + k] = syls[k]
                    } else {
                        for (k in 0 until runLen) {
                            val one = Engine.readingHint(h, atoms[start + k].candidate.toString()).trim()
                            tokens[start + k] = if (one.isNotEmpty() && !one.contains(' ')) one else "*"
                        }
                    }
                    continue
                }
                tokens[i] = "*"
                i++
            }
            return tokens.joinToString(" ")
        }
        val probe = UserDictCodec.regexProbe(w) ?: return ""
        return Engine.readingHint(h, probe).trim().replace(Regex("\\s+"), " ")
    }

    private fun forceAutoFill() {
        val w = wordEdit?.text?.toString()?.trim().orEmpty()
        if (w.isEmpty()) {
            setStatus("请先在左侧输入词，再点自动补全")
            return
        }
        val isRegex = UserDictCodec.isRegex(w)
        if (!isRegex && (w.length > 16 || w.any { it.code !in 0x4E00..0x9FFF })) {
            setStatus("词需为 1–16 个汉字（或含正则符号时按正则处理）")
            return
        }
        val seq = ++autoSeq
        setStatus(if (isRegex) "自动补全正则中：$w …" else "自动补全中：$w …")
        Thread {
            val h = Engine.get(this)
            val pred = if (h != 0L) {
                if (isRegex) regexAutoReading(w, h) else Engine.readingHint(h, w)
            } else ""
            runOnUiThread {
                if (seq != autoSeq || isFinishing) return@runOnUiThread
                if (wordEdit?.text?.toString()?.trim() != w) return@runOnUiThread
                val target = readEdit ?: return@runOnUiThread
                if (pred.isEmpty()) {
                    setStatus(if (isRegex) "无法自动补全正则，请手填读音（通配位置可写 . / * 保留模型读音）"
                    else "无法自动补全：$w")
                    return@runOnUiThread
                }
                // 手工改过右侧也强制替换回模型/当前词典读音。
                target.setText(pred)
                target.setSelection(pred.length)
                autoReading = pred
                setStatus(if (isRegex) "已自动补全正则：$w → $pred（标点已同步，可继续修改）"
                else "已自动补全并替换右侧：$w → $pred（可继续修改）")
            }
        }.start()
    }

    private fun maxListPage(): Int = maxOf(0, (entries.size - 1) / LIST_PAGE_SIZE)

    private fun changeListPage(delta: Int) {
        val np = (listPage + delta).coerceIn(0, maxListPage())
        if (np == listPage) return
        listPage = np
        refreshTable()
    }

    private fun hline(): View = View(this).apply { setBackgroundColor(line) }
    private fun vline(): View = View(this).apply { setBackgroundColor(line) }

    private fun refreshPager() {
        pagerBar.removeAllViews()
        listPage = listPage.coerceIn(0, maxListPage())
        val pages = maxListPage() + 1

        fun pbtn(label: String, enabled: Boolean, delta: Int): TextView =
            TextView(this).apply {
                text = label
                contentDescription = if (delta < 0) "上一页" else "下一页"
                textSize = 18f
                typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
                setTextColor(if (enabled) fg else line)
                gravity = Gravity.CENTER
                includeFontPadding = false
                setBackgroundColor(bg)
                isEnabled = enabled
                isClickable = enabled
                if (enabled) setOnClickListener { changeListPage(delta) }
            }

        pagerBar.addView(pbtn("◀", listPage > 0, -1),
            LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 1f))
        pagerBar.addView(vline(), LinearLayout.LayoutParams(dp(1), ViewGroup.LayoutParams.MATCH_PARENT))
        pagerBar.addView(TextView(this).apply {
            text = "${listPage + 1}/$pages · 共 ${entries.size} 条"
            textSize = 12f
            typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
            setTextColor(fg)
            gravity = Gravity.CENTER
            includeFontPadding = false
            setBackgroundColor(bg)
        }, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 8f))
        pagerBar.addView(vline(), LinearLayout.LayoutParams(dp(1), ViewGroup.LayoutParams.MATCH_PARENT))
        pagerBar.addView(pbtn("▶", listPage < maxListPage(), 1),
            LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 1f))
    }

    private fun refreshTable() {
        val keepW = wordEdit?.text?.toString()
        val keepR = readEdit?.text?.toString()
        tableHost.removeAllViews()
        wordEdit = null
        readEdit = null
        listPage = listPage.coerceIn(0, maxListPage())
        refreshPager()

        val table = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackground(border(bg))
            setPadding(dp(1), dp(1), dp(1), dp(1))
        }

        addSheetRow(
            table, "", 24,
            listOf(
                textCell("A  词/正则", true) to colWeights[0],
                textCell("B  词典读音", true) to colWeights[1],
                textCell("C  操作", true) to colWeights[2],
            ),
            header = true,
        )

        val we = makeInput("word", "输入词或正则")
        val re = makeInput("read", "读音")
        suppressWordWatch = true
        if (keepW != null) we.setText(keepW)
        if (keepR != null) re.setText(keepR)
        suppressWordWatch = false
        wordEdit = we
        readEdit = re
        addSheetRow(
            table, "1", 48,
            listOf(
                we to colWeights[0],
                re to colWeights[1],
                actionCell("保存") { saveCurrent() } to colWeights[2],
            ),
        )

        val all = entries.entries.toList()
        val start = listPage * LIST_PAGE_SIZE
        var rowNo = start + 2
        for ((w, r) in all.drop(start).take(LIST_PAGE_SIZE)) {
            addSheetRow(
                table, rowNo.toString(), 36,
                listOf(
                    actionCell(w) { loadEntry(w, r) }.apply {
                        gravity = Gravity.CENTER_VERTICAL or Gravity.START
                        setPadding(dp(7), 0, dp(4), 0)
                        maxLines = 1
                        ellipsize = TextUtils.TruncateAt.END
                    } to colWeights[0],
                    actionCell(r) { loadEntry(w, r) }.apply {
                        gravity = Gravity.CENTER_VERTICAL or Gravity.START
                        setPadding(dp(7), 0, dp(4), 0)
                        maxLines = 1
                        ellipsize = TextUtils.TruncateAt.END
                    } to colWeights[1],
                    actionCell("删") { deleteEntry(w) } to colWeights[2],
                ),
            )
            rowNo++
        }
        tableHost.addView(table, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))

        activeField = we
        mode = "word"
        wordBuf = ""
        we.requestFocus()
        renderKeyboard()
    }

    // ---- 自家键盘（标准输入法布局：QWERTY + 数字小标，A 行半格错位，Z 行 ⇧ / ⌫） ----
    private fun keyView(
        label: String,
        hint: String = "",
        size: Float = if (label.length > 1) 12f else 16f,
        highlight: Boolean = false,
        onClick: () -> Unit,
    ): View {
        val shown = if (shiftOn && label.length == 1 && label[0] in 'a'..'z') {
            label.uppercase()
        } else {
            label
        }
        val tile = FrameLayout(this).apply {
            setBackgroundColor(if (highlight) headBg else bg)
            setOnClickListener { onClick() }
        }
        val letter = TextView(this).apply {
            text = shown
            textSize = size
            typeface = Typeface.create(
                Typeface.MONOSPACE,
                if (label.length > 1) Typeface.BOLD else Typeface.NORMAL
            )
            setTextColor(fg)
            gravity = Gravity.CENTER
            includeFontPadding = false
            setBackgroundColor(Color.TRANSPARENT)
        }
        tile.addView(letter, FrameLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT))
        if (hint.isNotEmpty()) {
            val small = TextView(this).apply {
                text = hint
                textSize = 8f
                typeface = Typeface.MONOSPACE
                setTextColor(dim)
                gravity = Gravity.CENTER
                includeFontPadding = false
                setBackgroundColor(Color.TRANSPARENT)
            }
            tile.addView(small, FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(12)).apply {
                gravity = Gravity.TOP or Gravity.CENTER_HORIZONTAL
                topMargin = dp(2)
            })
        }
        return tile
    }

    private fun addKeyRow(
        keys: List<Pair<String, Float>>,
        hints: Map<String, String> = emptyMap(),
    ) {
        keyBox.addView(hline(), LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, dp(1)))
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setBackgroundColor(bg)
        }
        keys.forEachIndexed { idx, (label, weight) ->
            if (idx > 0) {
                row.addView(vline(), LinearLayout.LayoutParams(
                    dp(1), ViewGroup.LayoutParams.MATCH_PARENT))
            }
            val v = keyView(label, hint = hints[label].orEmpty()) { onKey(label) }
            row.addView(v, LinearLayout.LayoutParams(
                0, ViewGroup.LayoutParams.MATCH_PARENT, weight))
        }
        keyBox.addView(row, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, dp(44)))
    }

    /** A/S/D 行居中半格错位，模拟系统输入法键盘排布。 */
    private fun addStaggeredLetterRow(labels: List<String>) {
        keyBox.addView(hline(), LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, dp(1)))
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setBackgroundColor(bg)
        }
        row.addView(View(this).apply { setBackgroundColor(bg) },
            LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 0.5f))
        labels.forEachIndexed { idx, label ->
            if (idx > 0) {
                row.addView(vline(), LinearLayout.LayoutParams(
                    dp(1), ViewGroup.LayoutParams.MATCH_PARENT))
            }
            row.addView(keyView(label) { onKey(label) }, LinearLayout.LayoutParams(
                0, ViewGroup.LayoutParams.MATCH_PARENT, 1f))
        }
        row.addView(View(this).apply { setBackgroundColor(bg) },
            LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 0.5f))
        keyBox.addView(row, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, dp(44)))
    }

    private fun addSymbolRow(keys: List<String>) {
        keyBox.addView(hline(), LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, dp(1)))
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setBackgroundColor(bg)
        }
        keys.forEachIndexed { idx, label ->
            if (idx > 0) {
                row.addView(vline(), LinearLayout.LayoutParams(
                    dp(1), ViewGroup.LayoutParams.MATCH_PARENT))
            }
            val v = TextView(this).apply {
                text = label
                textSize = if (label == "⌫") 18f else 17f
                typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
                setTextColor(fg)
                gravity = Gravity.CENTER
                includeFontPadding = false
                setBackgroundColor(bg)
                setOnClickListener {
                    if (label == "⌫") backspace() else insertText(label)
                    updateKbInfo()
                }
            }
            row.addView(v, LinearLayout.LayoutParams(
                0, ViewGroup.LayoutParams.MATCH_PARENT, 1f))
        }
        keyBox.addView(row, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, dp(44)))
    }

    private fun renderKeyboard() {
        kbHost.removeAllViews()
        keyBox = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackground(border(bg))
            setPadding(dp(1), dp(1), dp(1), dp(1))
        }
        kbHost.addView(keyBox, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))

        bufView = TextView(this).apply {
            textSize = 12f
            typeface = Typeface.MONOSPACE
            setTextColor(fg)
            setPadding(dp(8), 0, dp(4), 0)
            includeFontPadding = false
            gravity = Gravity.CENTER_VERTICAL
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            setBackgroundColor(bg)
        }
        fun topAction(label: String, desc: String, onClick: () -> Unit): TextView =
            TextView(this).apply {
                text = label
                contentDescription = desc
                textSize = 12f
                typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
                setTextColor(fg)
                gravity = Gravity.CENTER
                includeFontPadding = false
                setBackgroundColor(bg)
                setOnClickListener { onClick() }
            }
        // 第一行：状态文字(6列) + 符号/字母切换(1列) + 自动补全(2列) + 清空(1列)。
        val topRow = SpanRow(this, listOf(6, 1, 2, 1))
        topRow.addView(bufView)
        topRow.addView(topAction(
            if (symOn) "abc" else "符",
            if (symOn) "返回字母键盘" else "输入正则符号"
        ) {
            symOn = !symOn
            renderKeyboard()
        })
        topRow.addView(topAction("自动补全", "自动补全读音") { forceAutoFill() })
        topRow.addView(topAction("清空", "清空当前输入") { clearActive() })
        keyBox.addView(topRow, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, dp(40)))
        keyBox.addView(hline(), LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, dp(1)))
        if (symOn) {
            addSymbolRow(listOf("[", "]", "(", ")", "?", "*", "+", "|", ".", "\\"))
            addSymbolRow(listOf("^", "$", "{", "}", ",", "，", "。", "、", "-", "⌫"))
            updateKbInfo()
            return
        }

        candBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setBackgroundColor(bg)
        }
        // 候选行直接做成扁平的 10 列网格：8 个候选格 + ◀ + ▶，
        // 分隔线和每个格子的权重与下方字母键完全一致，保证列线上下对齐。
        candCells = List(CAND_PAGE_SIZE) { i ->
            if (i > 0) candBar.addView(vline(), LinearLayout.LayoutParams(
                dp(1), ViewGroup.LayoutParams.MATCH_PARENT))
            val v = TextView(this).apply {
                text = ""
                textSize = 19f
                typeface = Typeface.MONOSPACE
                setTextColor(fg)
                gravity = Gravity.CENTER
                includeFontPadding = false
                setBackgroundColor(bg)
            }
            candBar.addView(v, LinearLayout.LayoutParams(
                0, ViewGroup.LayoutParams.MATCH_PARENT, 1f))
            v
        }
        fun arrow(label: String, desc: String, onClick: () -> Unit): TextView =
            TextView(this).apply {
                text = label
                contentDescription = desc
                textSize = 16f
                typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
                setTextColor(fg)
                gravity = Gravity.CENTER
                includeFontPadding = false
                setBackgroundColor(bg)
                setOnClickListener { onClick() }
            }
        candBar.addView(vline(), LinearLayout.LayoutParams(
            dp(1), ViewGroup.LayoutParams.MATCH_PARENT))
        candPrev = arrow("◀", "上一页候选") {
            if (candPage > 0) { candPage--; renderCandidates() }
        }
        candBar.addView(candPrev, LinearLayout.LayoutParams(
            0, ViewGroup.LayoutParams.MATCH_PARENT, 1f))
        candBar.addView(vline(), LinearLayout.LayoutParams(
            dp(1), ViewGroup.LayoutParams.MATCH_PARENT))
        candNext = arrow("▶", "下一页候选") {
            if (candPage < maxCandPage()) { candPage++; renderCandidates() }
        }
        candBar.addView(candNext, LinearLayout.LayoutParams(
            0, ViewGroup.LayoutParams.MATCH_PARENT, 1f))
        candSep = hline()
        keyBox.addView(candSep, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, dp(1)))
        keyBox.addView(candBar, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, dp(42)))

        // 读音模式下候选行同一位置显示 1 2 3 4 5（空格单独放最下面并放大）。
        digitBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setBackgroundColor(bg)
        }
        val digitKeys = listOf("1", "2", "3", "4", "5")
        digitKeys.forEachIndexed { idx, label ->
            if (idx > 0) {
                digitBar.addView(vline(), LinearLayout.LayoutParams(
                    dp(1), ViewGroup.LayoutParams.MATCH_PARENT))
            }
            val shown = if (label == "5") "5·轻声" else label
            val v = TextView(this).apply {
                text = shown
                textSize = if (label == "5") 13f else 18f
                typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
                setTextColor(fg)
                gravity = Gravity.CENTER
                includeFontPadding = false
                setBackgroundColor(bg)
                setOnClickListener { onKey(label) }
            }
            digitBar.addView(v, LinearLayout.LayoutParams(
                0, ViewGroup.LayoutParams.MATCH_PARENT, 2f))
        }
        digitSep = hline()
        keyBox.addView(digitSep, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, dp(1)))
        keyBox.addView(digitBar, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, dp(42)))

        // 标准输入法布局：
        // Q 行 q..p（键左上角小标数字 1..0）
        // A 行 a..l 居中半格错位（无 ⌫）
        // Z 行 ⇧ + z..m + ⌫（两侧宽键），自动补全/清空仍在第一行。
        val digitHints = mapOf(
            "q" to "1", "w" to "2", "e" to "3", "r" to "4", "t" to "5",
            "y" to "6", "u" to "7", "i" to "8", "o" to "9", "p" to "0",
        )
        addKeyRow(listOf(
            "q" to 1f, "w" to 1f, "e" to 1f, "r" to 1f, "t" to 1f,
            "y" to 1f, "u" to 1f, "i" to 1f, "o" to 1f, "p" to 1f,
        ), hints = digitHints)
        addStaggeredLetterRow(listOf(
            "a", "s", "d", "f", "g", "h", "j", "k", "l",
        ))

        keyBox.addView(hline(), LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, dp(1)))
        val zRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setBackgroundColor(bg)
        }
        val zItems: List<Pair<View, Float>> = listOf(
            keyView("⇧", size = 18f, highlight = shiftOn) {
                shiftOn = !shiftOn
                renderKeyboard()
            } to 1.5f,
            keyView("z") { onKey("z") } to 1f,
            keyView("x") { onKey("x") } to 1f,
            keyView("c") { onKey("c") } to 1f,
            keyView("v") { onKey("v") } to 1f,
            keyView("b") { onKey("b") } to 1f,
            keyView("n") { onKey("n") } to 1f,
            keyView("m") { onKey("m") } to 1f,
            keyView("⌫", size = 18f) { onKey("⌫") } to 1.5f,
        )
        zItems.forEachIndexed { idx, (view, weight) ->
            if (idx > 0) {
                zRow.addView(vline(), LinearLayout.LayoutParams(
                    dp(1), ViewGroup.LayoutParams.MATCH_PARENT))
            }
            zRow.addView(view, LinearLayout.LayoutParams(
                0, ViewGroup.LayoutParams.MATCH_PARENT, weight))
        }
        keyBox.addView(zRow, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, dp(44)))

        // 空格行始终占位（词模式点击不插入），保证左右字段切换时候选/数字行及字母键位置不变。
        spaceBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setBackgroundColor(bg)
        }
        val spaceView = TextView(this).apply {
            text = "空格"
            textSize = 17f
            typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
            setTextColor(fg)
            gravity = Gravity.CENTER
            includeFontPadding = false
            setBackgroundColor(bg)
            setOnClickListener {
                if (mode == "read") insertText(" ")
                else setStatus("词输入请点候选字上屏")
            }
        }
        spaceBar.addView(spaceView, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT))
        spaceSep = hline()
        keyBox.addView(spaceSep, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, dp(1)))
        keyBox.addView(spaceBar, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, dp(48)))
        updateKbInfo()
    }

    private fun maxCandPage(): Int = maxOf(0, (candList.size - 1) / CAND_PAGE_SIZE)

    private fun renderCandidates() {
        if (!::candCells.isInitialized) return
        val pages = maxOf(1, (candList.size + CAND_PAGE_SIZE - 1) / CAND_PAGE_SIZE)
        candPage = candPage.coerceIn(0, pages - 1)
        candPrev.setTextColor(if (candPage > 0) fg else line)
        candNext.setTextColor(if (candPage < pages - 1) fg else line)
        val start = candPage * CAND_PAGE_SIZE
        val items = candList.drop(start).take(CAND_PAGE_SIZE)
        bufView.text = when {
            wordBuf.isEmpty() -> "输入拼音后点候选字上屏"
            candList.isEmpty() -> "拼音：$wordBuf · 无候选"
            else -> "拼音：$wordBuf · 候选 ${candPage + 1}/$pages（${candList.size}字）"
        }
        candCells.forEachIndexed { i, v ->
            if (i < items.size) {
                val ch = items[i]
                v.text = ch
                v.setOnClickListener {
                    insertText(ch)
                    wordBuf = ""
                    updateKbInfo()
                }
            } else {
                v.text = ""
                v.setOnClickListener(null)
            }
        }
    }

    private fun updateKbInfo() {
        if (!::bufView.isInitialized) return
        if (symOn) {
            bufView.text = "符号键盘：点 abc 返回；可输入 [ ] ( ) ? * + | . \\ 等"
            return
        }
        if (mode == "word") {
            candSep.visibility = View.VISIBLE
            candBar.visibility = View.VISIBLE
            digitSep.visibility = View.GONE
            digitBar.visibility = View.GONE
            // 左右字段切换时保持键盘总高度/按键位置不变（空格行始终占位）。
            spaceSep.visibility = View.VISIBLE
            spaceBar.visibility = View.VISIBLE
            candList = if (wordBuf.isEmpty()) emptyList() else pinyinChars[wordBuf].orEmpty()
            candPage = 0
            renderCandidates()
        } else {
            candSep.visibility = View.GONE
            candBar.visibility = View.GONE
            digitSep.visibility = View.VISIBLE
            digitBar.visibility = View.VISIBLE
            spaceSep.visibility = View.VISIBLE
            spaceBar.visibility = View.VISIBLE
            bufView.text = "读音输入：字母+1-5（5=轻声）+空格；通配位可写 . / * 保留模型读音"
        }
    }

    private fun onKey(k: String) {
        when (k) {
            "⌫" -> backspace()
            "清空" -> clearActive()
            "自动补全" -> forceAutoFill()
            "空格" -> if (mode == "read") insertText(" ")
            else -> if (mode == "word") {
                if (k.length == 1 && k[0] in 'a'..'z' && wordBuf.length < 12) {
                    wordBuf += k
                    updateKbInfo()
                }
            } else {
                insertText(k)
            }
        }
    }

    private fun insertText(s: String) {
        val f = activeField ?: return
        val rawA = f.selectionStart
        val rawB = f.selectionEnd
        val a = if (rawA < 0 || rawB < 0) f.text.length else minOf(rawA, rawB)
        val b = if (rawA < 0 || rawB < 0) f.text.length else maxOf(rawA, rawB)
        f.text.replace(a, b, s)
        f.setSelection(a + s.length)
    }

    private fun deleteChar() {
        val f = activeField ?: return
        val rawA = f.selectionStart
        val rawB = f.selectionEnd
        if (rawA < 0 || rawB < 0) return
        val a = maxOf(0, minOf(rawA, rawB))
        val b = maxOf(rawA, rawB)
        if (b > a) {
            f.text.delete(a, b)
            f.setSelection(a)
        } else if (a > 0) {
            f.text.delete(a - 1, a)
            f.setSelection(a - 1)
        }
    }

    private fun backspace() {
        if (mode == "word" && wordBuf.isNotEmpty()) {
            wordBuf = wordBuf.dropLast(1)
            updateKbInfo()
        } else {
            deleteChar()
        }
    }

    private fun clearActive() {
        if (mode == "word") {
            wordBuf = ""
            wordEdit?.setText("")
            updateKbInfo()
        } else {
            readEdit?.setText("")
        }
    }

    // ---- 保存/加载/删除词条 ----------------------------------------------------
    private fun saveCurrent(): Boolean {
        val w = wordEdit?.text?.toString()?.trim().orEmpty()
        val r = normReading(readEdit?.text?.toString().orEmpty())
        if (w.isEmpty()) {
            setStatus("请输入左边的词或正则")
            return false
        }
        UserDictCodec.wordError(w)?.let { setStatus(it); return false }
        UserDictCodec.readingError(r, w, UserDictCodec.isRegex(w))?.let {
            setStatus(it)
            return false
        }
        val existed = entries.containsKey(w)
        entries[w] = r
        if (!saveEntries()) return false
        val isRegex = UserDictCodec.isRegex(w)
        setStatus(
            when {
                existed -> "已更新：$w → $r"
                isRegex -> "已添加正则：$w → $r（共 ${entries.size} 条）"
                else -> "已添加：$w → $r（共 ${entries.size} 条）"
            }
        )
        suppressWordWatch = true
        wordEdit?.setText("")
        readEdit?.setText("")
        suppressWordWatch = false
        autoReading = ""
        autoSeq++
        refreshTable()
        return true
    }

    private fun loadEntry(w: String, r: String) {
        suppressWordWatch = true
        wordEdit?.setText(w)
        readEdit?.setText(r)
        suppressWordWatch = false
        wordEdit?.setSelection(w.length)
        wordBuf = ""
        autoReading = r
        autoSeq++
        setStatus(
            if (UserDictCodec.isRegex(w)) "已载入正则：$w → $r；可修改保存或删除"
            else "已载入：$w → $r；可修改保存或删除"
        )
        activeField = wordEdit
        mode = "word"
        wordEdit?.requestFocus()
        renderKeyboard()
    }

    private fun deleteEntry(w: String) {
        val r = entries.remove(w) ?: return
        saveEntries()
        setStatus("已删除：$w → $r")
        refreshTable()
    }
}
