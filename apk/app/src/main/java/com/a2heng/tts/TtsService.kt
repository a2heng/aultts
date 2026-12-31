package com.a2heng.tts

import android.media.AudioFormat
import android.speech.tts.SynthesisCallback
import android.speech.tts.SynthesisRequest
import android.speech.tts.TextToSpeech
import android.speech.tts.TextToSpeechService
import android.speech.tts.Voice
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

/**
 * 把 Rust 引擎暴露成系统 TTS 服务：任何 App 走 android.speech.tts.TextToSpeech
 * 都能选到它。语速 / 音高读 App 主页设置，调用方 speechRate / pitch 一律忽略；
 * APK 不做 EQ/音效。
 */
class TtsService : TextToSpeechService() {
    private val stopped = AtomicBoolean(false)
    /** 最近一次 onLoadLanguage / onLoadVoice 选中的音色名（框架会先调它们再合成）。 */
    @Volatile private var currentVoiceName: String? = null

    /**
     * 逐句 PCM 缓存（LRU）：翻页/回读/重复段落直接复用，省掉重复合成。
     * Android TTS API 没有“预取下一段”的接口，客户端如果自己预生成（synthesizeToFile）
     * 那是它的事；我们能做的是把已经算过的句子记住。
     */
    private val cache = object : LinkedHashMap<String, ByteArray>(32, 0.75f, true) {}
    private var cacheBytes = 0L
    private val cacheLimit = 8L * 1024 * 1024

    override fun onIsLanguageAvailable(lang: String?, country: String?, variant: String?): Int {
        val l = lang?.lowercase(Locale.ROOT) ?: return TextToSpeech.LANG_NOT_SUPPORTED
        val supported = when (l) {
            "zho", "chi", "zh", "cmn" ->
                if (country.isNullOrEmpty() || country.equals("CHN", true) ||
                    country.equals("CN", true) || country.equals("TW", true)
                ) TextToSpeech.LANG_COUNTRY_AVAILABLE else TextToSpeech.LANG_AVAILABLE
            "eng", "en" -> TextToSpeech.LANG_AVAILABLE
            else -> TextToSpeech.LANG_NOT_SUPPORTED
        }
        // 只要引擎有可用音色，就不要对别的语言报“不支持”，
        // 否则读屏/阅读 App 会直接把整个引擎跳过。
        return if (supported == TextToSpeech.LANG_NOT_SUPPORTED && voices().isNotEmpty()) {
            TextToSpeech.LANG_AVAILABLE
        } else {
            supported
        }
    }

    override fun onGetFeaturesForLanguage(
        lang: String?, country: String?, variant: String?,
    ): Set<String> = setOf(TextToSpeech.Engine.KEY_FEATURE_EMBEDDED_SYNTHESIS)

    override fun onGetLanguage(): Array<String> = arrayOf("zho", "CHN", "")

    /**
     * 系统「试听」的行为：settings 会直接用合成接口朗读它自己的示例文本，
     * 所以引擎侧不需要额外接口；这里只保证默认语音可查。
     */

    override fun onLoadLanguage(lang: String?, country: String?, variant: String?): Int {
        val r = onIsLanguageAvailable(lang, country, variant)
        val en = lang?.lowercase(Locale.ROOT)?.startsWith("en") == true
        currentVoiceName = idOf(voices().firstOrNull { it.zh != en } ?: voices().first())
        return r
    }

    override fun onStop() {
        stopped.set(true)
        // 让 Rust 侧尽快放弃当前合成，而不是等它跑完再开始下一个
        Native.cancel()
        android.util.Log.i("aultts", "svc stop (cancelled)")
    }

    private fun voices() = VoiceCatalog.get(this)
    /** 说话人的号就是名字（NV1 / 后续 NAN1），不拼数字编号。 */
    private fun idOf(v: VoiceCatalog.Voice) = v.name

    override fun onIsValidVoiceName(voiceName: String?): Int =
        if (voices().any { idOf(it) == voiceName }) TextToSpeech.SUCCESS else TextToSpeech.ERROR

    override fun onLoadVoice(voiceName: String?): Int {
        val ok = onIsValidVoiceName(voiceName)
        if (ok == TextToSpeech.SUCCESS) currentVoiceName = voiceName
        return ok
    }

    override fun onGetDefaultVoiceNameFor(lang: String?, country: String?, variant: String?): String {
        val en = lang?.lowercase(Locale.ROOT)?.startsWith("en") == true
        // 默认音色 = App 里选的那个（同语言时），这样框架传下来的 voiceName
        // 不会把用户的选择冲掉。
        val pinned = VoiceCatalog.byName(this, Engine.Settings.voice(this))
        val v = if (pinned != null && pinned.zh != en) pinned
        else voices().firstOrNull { it.zh != en } ?: voices().first()
        return idOf(v)
    }

    override fun onGetVoices(): List<Voice> = voices().map { v ->
        Voice(
            idOf(v),
            Locale.forLanguageTag(if (v.zh) "zh-CN" else "en-US"),
            Voice.QUALITY_NORMAL,
            Voice.LATENCY_VERY_LOW,
            false,
            onGetFeaturesForLanguage(if (v.zh) "zho" else "eng", null, null),
        )
    }

    /** 用引擎自己的规则切块；失败时退回整段。 */
    private fun splitSentences(handle: Long, text: String): List<String> {
        val lines = runCatching { Native.splitText(handle, text) }.getOrDefault("")
            .split('\n').map { it.trim() }.filter { it.isNotEmpty() }
        if (lines.isEmpty()) return listOf(text)
        // 引擎按硬标点断句；单句仍很长时再按逗号/顿号/冒号切细，降低首块合成时间。
        val out = ArrayList<String>()
        for (line in lines) {
            if (line.length <= MAX_CHUNK) {
                out.add(line)
                continue
            }
            val buf = StringBuilder()
            for (ch in line) {
                buf.append(ch)
                if (ch in "，,、：:" && buf.length >= MIN_CHUNK) {
                    out.add(buf.toString())
                    buf.setLength(0)
                }
            }
            if (buf.isNotBlank()) out.add(buf.toString())
        }
        // 纯标点/空白的块（句末引号、省略号）没有可读内容，直接丢掉：
        // 送进引擎只会得到空音素，旧版本会因此把整个 TTS 进程 abort。
        return out.filter { chunk -> chunk.any { it.isLetterOrDigit() } }
    }

    private fun reportError(callback: SynthesisCallback, code: Int = TextToSpeech.ERROR) {
        // 只 return 不报错会被框架当成“成功但空音频”，读屏会以为一切正常
        runCatching { callback.error(code) }
        runCatching { callback.done() }
    }

    @Synchronized
    override fun onSynthesizeText(request: SynthesisRequest, callback: SynthesisCallback) {
        stopped.set(false)
        val text = request.text ?: return reportError(callback, TextToSpeech.ERROR_INVALID_REQUEST)
        // 语速/音高读 App 主页设置：完全无视调用方（系统 TTS 滑杆或
        // 第三方 App 传入）的 request.speechRate / request.pitch。
        val settings = Engine.Settings
        val speed = settings.speed(this)
        val pitch = settings.pitch(this)
        android.util.Log.i(
            "aultts",
            "svc synth app_speed=$speed app_pitch=$pitch " +
                "(ignored system rate=${request.speechRate} pitch=${request.pitch}) " +
                "voice=${request.voiceName} lang=${request.language}/${request.country} " +
                "len=${request.text?.length}",
        )
        // 音色（说话人）跟随调用方/App，不按文本切换：一个说话人就能读中英。
        // 纯英文走 en；含中文走中文路径（中文路径内部处理夹在其中的英文词）。
        val reqText = request.text ?: ""
        val hasCjk = reqText.any { it.code in 0x4E00..0x9FFF }
        val appVoice = VoiceCatalog.byName(this, settings.voice(this))
        val reqVoice = VoiceCatalog.byName(this, request.voiceName)
        val voice = appVoice ?: reqVoice ?: voices().firstOrNull()
        val lang = when {
            hasCjk -> "zh"
            reqText.any { it.isLetter() } -> "en"
            request.language?.lowercase(Locale.ROOT)?.startsWith("en") == true -> "en"
            request.language?.lowercase(Locale.ROOT)?.startsWith("zh") == true -> "zh"
            voice != null -> if (voice.zh) "zh" else "en"
            else -> "zh"
        }

        val handle = Engine.get(this)
        if (handle == 0L) return reportError(callback, TextToSpeech.ERROR_SERVICE)
        Native.setThreads(Engine.Settings.threads(this))
        val debugInfo = Engine.debugText(handle, text).trim()
        if (debugInfo.isNotEmpty()) debugInfo.lines().forEach { CliLog.emit(it) }
        val voiceName = voice?.name ?: VoiceCatalog.defaultName(this)
        var started = false
        val t0 = System.currentTimeMillis()

        fun synthBytes(sentence: String): ByteArray? {
            val key = "$voiceName|$speed|$pitch|$lang|$sentence"
            cache[key]?.let {
                android.util.Log.i("aultts", "cache hit len=${it.size / 2}")
                return it
            }
            val ts = System.currentTimeMillis()
            val raw = Cpu.on(Cpu.allMask) {
                Engine.synth(this, handle, sentence, lang, speed, pitch, voiceName)
            }
            val pcm = trimEdgeZeros(raw)
            if (pcm.isEmpty()) return null
            val ms = System.currentTimeMillis() - ts
            val audio = pcm.size / SR.toDouble()
            if (audio > 0.0) {
                val rtf = (ms / 1000.0) / audio
                val realtime = if (ms > 0) audio * 1000.0 / ms else 0.0
                CliLog.emit(String.format(java.util.Locale.US,
                    "系统 TTS 合成：%.2fs · %d ms · RTF %.3f · 实时率 %.2f×",
                    audio, ms, rtf, realtime))
            }
            val bytes = ByteArray(pcm.size * 2)
            for (k in pcm.indices) {
                val v = (pcm[k] * 32767.0f).toInt().coerceIn(-32768, 32767)
                bytes[2 * k] = (v and 0xFF).toByte()
                bytes[2 * k + 1] = ((v shr 8) and 0xFF).toByte()
            }
            if (bytes.size <= 512 * 1024) {
                cache[key] = bytes
                cacheBytes += bytes.size
                while (cacheBytes > cacheLimit && cache.isNotEmpty()) {
                    val it = cache.entries.iterator()
                    val e = it.next()
                    cacheBytes -= e.value.size
                    it.remove()
                }
            }
            return bytes
        }

        // 逐句合成 + 逐段送音频：第一句合成完就开始出声，后面的句子在播放期间并行补上，
        // 避免整段合成完才出声导致的“段首停顿”。引擎每段自带 6*hop 首尾静音（约 256ms
        // 各一端）用于独立播放；这里逐块 trimEdgeZeros，避免拼接后每个标点/句子出现
        // ~512ms 的重复静音，再按标点补回原本的句内停顿。
        val maxBuf = callback.maxBufferSize.coerceAtLeast(2048) and 1.inv()
        fun sendBytes(bytes: ByteArray): Boolean {
            var off = 0
            while (off < bytes.size) {
                if (stopped.get()) return false
                val n = minOf(maxBuf, bytes.size - off)
                if (callback.audioAvailable(bytes, off, n) != TextToSpeech.SUCCESS) return false
                off += n
            }
            return true
        }
        val chunks = splitSentences(handle, text)
        for ((ci, sentence) in chunks.withIndex()) {
            if (stopped.get()) break
            val bytes = synthBytes(sentence) ?: continue
            if (!started) {
                if (callback.start(SR, AudioFormat.ENCODING_PCM_16BIT, 1) != TextToSpeech.SUCCESS) {
                    return
                }
                started = true
                android.util.Log.i("aultts", "first audio in ${System.currentTimeMillis() - t0} ms")
            }
            if (!sendBytes(bytes)) return
            if (ci < chunks.lastIndex && !stopped.get()) {
                val gapSamples = pauseMsAfter(sentence) * SR / 1000
                if (gapSamples > 0 && !sendBytes(ByteArray(gapSamples * 2))) return
            }
        }
        if (!started) return reportError(callback)
        if (stopped.get()) reportError(callback) else callback.done()
    }

    companion object {
        const val SR = 24000
        private const val MAX_CHUNK = 24
        private const val MIN_CHUNK = 4
        private val TRIM_QUOTES = "”’」』）)】》\"'".toSet()

        /** 去掉引擎每段首尾的 6*hop 纯零 padding（独立播放用），避免分块拼接后静音翻倍。 */
        private fun trimEdgeZeros(pcm: FloatArray): FloatArray {
            var a = 0
            val n = pcm.size
            while (a < n && pcm[a] == 0f) a++
            var b = n
            while (b > a && pcm[b - 1] == 0f) b--
            if (a == 0 && b == n) return pcm
            return if (b > a) pcm.copyOfRange(a, b) else FloatArray(0)
        }

        /** 分块边界在块尾标点处补回句内停顿（ms），与全句合成内部标点表一致。 */
        private fun pauseMsAfter(chunk: String): Int {
            var i = chunk.length - 1
            while (i >= 0 && (chunk[i].isWhitespace() || chunk[i] in TRIM_QUOTES)) i--
            if (i < 0) return 0
            return when (chunk[i]) {
                '，', ',', '、', '：', ':', '；', ';' -> 128
                '。', '.', '！', '!', '？', '?', '…' -> 256
                else -> 0
            }
        }
    }
}
