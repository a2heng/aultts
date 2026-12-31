package com.a2heng.tts

import java.util.regex.Pattern

/**
 * 用户词典 TSV 编解码：与运行时 filesDir/user_g2pw_gate.tsv 完全同格式。
 * 导出/导入共用同一套校验，避免外部手改文件带进非法读音。
 * 词列支持基础正则（含 [ ] ? * + | ( ) . \ 等符号）；纯汉字仍按精确词处理。
 * 正则读音可以是纯拼音（整段匹配字数=音节数），也可以在简单正则中用
 * . / .*? / * 等通配占位同步左侧符号，表示该位置保留模型原读音。
 */
internal object UserDictCodec {
    const val MAX_IMPORT_BYTES = 2 * 1024 * 1024
    const val MAX_REGEX_CHARS = 40
    const val MAX_SYLLABLES = 16
    private val SYLLABLE_RE = Regex("^[a-z]+[1-5]$")
    private val PLACEHOLDER_RE = Regex("^[.*+?{}0-9]+$")
    private val REGEX_META = charArrayOf(
        '\\', '.', '+', '*', '?', '(', ')', '[', ']', '{', '}', '|', '^', '$'
    )

    data class Parsed(
        val entries: LinkedHashMap<String, String>,
        val duplicateLines: Int,
    )

    sealed class ParseResult {
        data class Ok(val parsed: Parsed) : ParseResult()
        data class Fail(val message: String) : ParseResult()
    }

    /** 简单正则的顶层项：字面字/字表/./量词，每项对应右侧一个读音或占位刻度。 */
    data class SimpleAtom(
        val source: String,
        val mirror: String?,
        val candidate: Char?,
        val hasQuantifier: Boolean,
    )

    private data class ClassInfo(
        val negated: Boolean,
        val content: String,
        val candidate: Char?,
    )

    fun isRegex(w: String): Boolean = w.any { it in REGEX_META }

    private fun isCjk(c: Char): Boolean = c.code in 0x4E00..0x9FFF

    private fun isPlaceholder(tok: String): Boolean =
        PLACEHOLDER_RE.matches(tok) && tok.any { it in ".*+?{}" }

    fun normalizeReading(s: String): String =
        s.trim().lowercase().replace("u:", "v").replace("ü", "v")
            .split(Regex("\\s+")).filter { it.isNotEmpty() }.joinToString(" ")

    fun wordError(w: String): String? {
        if (w.isEmpty()) return "词/正则不能为空"
        if (!isRegex(w)) {
            if (w.length > 16 || w.any { it.code !in 0x4E00..0x9FFF }) {
                return "词需为 1–16 个汉字（含正则符号时按正则处理）"
            }
            return null
        }
        if (w.length > MAX_REGEX_CHARS) return "正则最长 $MAX_REGEX_CHARS 个字符"
        if (w.any { it.isWhitespace() }) return "正则中不能有空格"
        // Rust regex 不支持 lookaround/backreference；提前拦截，避免导入后在手机上失效。
        if (w.contains("(?") || w.contains("\\k<") || Regex("\\\\[1-9]").containsMatchIn(w)) {
            return "不支持 (?...) / \\1 等高级写法；请用 [ ] ? ( ) | 等基础符号"
        }
        return try {
            Pattern.compile(w)
            null
        } catch (e: Exception) {
            "正则写法错误：${e.message ?: "请检查括号和符号"}"
        }
    }

    private fun parseQuantifierEnd(w: String, start: Int): Int {
        if (start >= w.length) return -1
        if (w[start] == '*' || w[start] == '+' || w[start] == '?') {
            var i = start + 1
            if (i < w.length && w[i] == '?') i++
            return i
        }
        if (w[start] == '{') {
            var i = start + 1
            var digits = 0
            while (i < w.length && w[i].isDigit()) { i++; digits++ }
            if (digits == 0) return -1
            if (i < w.length && w[i] == ',') {
                i++
                while (i < w.length && w[i].isDigit()) i++
            }
            if (i < w.length && w[i] == '}') {
                i++
                if (i < w.length && w[i] == '?') i++
                return i
            }
        }
        return -1
    }

    private fun parseCharClass(w: String, start: Int): Pair<ClassInfo, Int>? {
        var i = start + 1
        if (i > w.length) return null
        var negated = false
        if (i < w.length && w[i] == '^') { negated = true; i++ }
        val sb = StringBuilder()
        if (i < w.length && w[i] == ']') { sb.append(']'); i++ }
        var closed = false
        while (i < w.length) {
            val c = w[i]
            if (c == '\\') {
                if (i + 1 >= w.length) return null
                sb.append('\\').append(w[i + 1])
                i += 2
                continue
            }
            if (c == ']') { i++; closed = true; break }
            sb.append(c)
            i++
        }
        if (!closed) return null
        val content = sb.toString()
        val candidate = if (!negated && content.isNotEmpty() && content.all { isCjk(it) }) {
            content[0]
        } else null
        return ClassInfo(negated, content, candidate) to i
    }

    fun parseSimpleAtoms(w: String): List<SimpleAtom>? {
        val out = ArrayList<SimpleAtom>()
        var i = 0
        while (i < w.length) {
            val start = i
            var dotAtom = false
            var candidate: Char? = null
            when (w[i]) {
                '\\' -> {
                    if (i + 1 >= w.length) return null
                    val e = w[i + 1]
                    if (isCjk(e)) candidate = e
                    i += 2
                }
                '[' -> {
                    val r = parseCharClass(w, i) ?: return null
                    candidate = r.first.candidate
                    i = r.second
                }
                '.' -> { dotAtom = true; i++ }
                '(', ')', '|', '^', '$', '*', '+', '?', '{', '}' -> return null
                else -> {
                    val c = w[i]
                    if (isCjk(c)) candidate = c
                    i++
                }
            }
            var hasQuantifier = false
            if (i < w.length && (w[i] == '*' || w[i] == '+' || w[i] == '?' || w[i] == '{')) {
                val end = parseQuantifierEnd(w, i)
                if (end < 0) return null
                hasQuantifier = true
                i = end
            }
            val source = w.substring(start, i)
            out.add(SimpleAtom(
                source = source,
                mirror = if (dotAtom) source else null,
                candidate = if (hasQuantifier) null else candidate,
                hasQuantifier = hasQuantifier,
            ))
        }
        return if (out.isEmpty()) null else out
    }

    private fun probeSeq(w: String, start: Int, stopGroup: Boolean): Pair<String, Int>? {
        val out = StringBuilder()
        var i = start
        while (i < w.length) {
            when (val c = w[i]) {
                '|' -> {
                    var depth = 0
                    var j = i + 1
                    while (j < w.length) {
                        when (w[j]) {
                            '\\' -> {
                                if (j + 1 >= w.length) return null
                                j += 2
                            }
                            '[' -> {
                                val r = parseCharClass(w, j) ?: return null
                                j = r.second
                            }
                            '(' -> { depth++; j++ }
                            ')' -> {
                                if (depth == 0) {
                                    return if (stopGroup) out.toString() to j + 1 else null
                                }
                                depth--
                                j++
                            }
                            else -> j++
                        }
                    }
                    return if (stopGroup) null else out.toString() to w.length
                }
                ')' -> {
                    return if (stopGroup) out.toString() to i + 1 else null
                }
                '^', '$' -> i++
                '(' -> {
                    if (i + 1 < w.length && w[i + 1] == '?') return null
                    val sub = probeSeq(w, i + 1, true) ?: return null
                    out.append(sub.first)
                    i = sub.second
                }
                '\\' -> {
                    if (i + 1 >= w.length) return null
                    val e = w[i + 1]
                    if (!isCjk(e)) return null
                    out.append(e)
                    i += 2
                }
                '[' -> {
                    val r = parseCharClass(w, i) ?: return null
                    val cand = r.first.candidate ?: return null
                    out.append(cand)
                    i = r.second
                }
                '.', '*', '+', '?', '{', '}' -> return null
                else -> {
                    if (!isCjk(c)) return null
                    out.append(c)
                    i++
                }
            }
        }
        return if (stopGroup) null else out.toString() to w.length
    }

    /** 复杂正则（| / 分组）取第一条具体汉字分支，用于调用模型自动补全读音。 */
    fun regexProbe(w: String): String? {
        val res = probeSeq(w, 0, false) ?: return null
        val s = res.first
        return if (s.isNotEmpty() && s.length <= MAX_SYLLABLES && s.all { isCjk(it) }) s else null
    }

    fun readingError(r: String, word: String, regex: Boolean = false): String? {
        if (r.isEmpty()) return "读音不能为空"
        val tokens = r.split(Regex("\\s+")).filter { it.isNotEmpty() }
        if (tokens.isEmpty()) return "读音不能为空"
        if (!regex) {
            if (tokens.size != word.length) {
                return "音节数 ${tokens.size} 与词长 ${word.length} 不一致：$r"
            }
            val bad = tokens.firstOrNull { !SYLLABLE_RE.matches(it) }
            if (bad != null) return "读音格式错误：$bad（需小写字母+声调1-5）"
            return null
        }
        if (tokens.size !in 1..MAX_SYLLABLES) {
            return "正则读音需 1–$MAX_SYLLABLES 个音节/占位（匹配几个字就写几个）"
        }
        val bad = tokens.firstOrNull { !SYLLABLE_RE.matches(it) && !isPlaceholder(it) }
        if (bad != null) {
            return "读音格式错误：$bad（需小写字母+声调1-5；正则通配位可写 . / *）"
        }
        if (tokens.any { isPlaceholder(it) }) {
            val atoms = parseSimpleAtoms(word)
                ?: return "含 . / * 占位时左侧只能写简单正则（字/字表/./量词，不含 | 或分组）"
            if (atoms.size != tokens.size) {
                return "通配占位需左右对齐：左侧 ${atoms.size} 项，右侧 ${tokens.size} 项（如 一行.*?字 → yi1 hang2 .*? zi4）"
            }
        }
        return null
    }

    fun parse(src: String): ParseResult {
        val out = LinkedHashMap<String, String>()
        var lineNo = 0
        var duplicates = 0
        for (rawLine in src.lineSequence()) {
            lineNo++
            val raw = rawLine.removePrefix("\uFEFF").trim()
            if (raw.isEmpty() || raw.startsWith("#")) continue
            val cols = raw.split('\t')
            if (cols.size != 2) {
                return ParseResult.Fail("第 $lineNo 行：应为 词<TAB>读音 两列")
            }
            val w = cols[0].trim()
            val r = normalizeReading(cols[1])
            wordError(w)?.let { return ParseResult.Fail("第 $lineNo 行：$it") }
            readingError(r, w, isRegex(w))?.let {
                return ParseResult.Fail("第 $lineNo 行：$it")
            }
            if (out.containsKey(w)) duplicates++
            out[w] = r
        }
        if (out.isEmpty()) return ParseResult.Fail("文件中没有有效词条")
        return ParseResult.Ok(Parsed(out, duplicates))
    }

    fun format(entries: Map<String, String>): String {
        if (entries.isEmpty()) return ""
        return entries.entries.sortedBy { it.key }
            .joinToString("\n") { "${it.key}\t${it.value}" } + "\n"
    }
}
