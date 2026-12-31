package com.a2heng.tts

import android.content.Context
import java.io.File

/** 进程内唯一的引擎句柄：UI 和系统 TTS 服务共用（同一进程，避免加载两份权重）。 */
object Engine {
    private val lock = Any()
    @Volatile private var handle = 0L

    /** APK 用户补充 G2PW 词典（不放进 weights/，避免被资产清理覆盖）。 */
    fun userGateFile(ctx: Context): File = File(ctx.filesDir, "user_g2pw_gate.tsv")

    fun refreshUserGate(ctx: Context) {
        val h = handle
        if (h != 0L) runCatching { Native.setUserGate(h, userGateFile(ctx).absolutePath) }
    }

    fun get(ctx: Context): Long {
        if (handle != 0L) return handle
        synchronized(lock) {
            if (handle != 0L) return handle
            // 直接读 APK assets（Stored 权重直接映射页，不落盘）；默认轻量模型懒加载。
            handle = Native.loadAssets(ctx.assets)
            if (handle != 0L) {
                runCatching { Native.setUserGate(handle, userGateFile(ctx).absolutePath) }
                Native.setThreads(Settings.threads(ctx))
                val voice0 = Settings.voice(ctx)
                Native.setVoice(handle, voice0)
                Native.setSpeaker(handle, VoiceCatalog.speakerId(ctx, voice0))
                Native.setLight(handle, Settings.light(ctx))
                Native.setFrontLight(handle, Settings.frontLight(ctx))
                // 启动时把当前音色/模式模型加载好，首次合成计时只含本体推理。
                runCatching { Native.preload(handle) }
            }
            return handle
        }
    }

    /** 合成并应用音量增益（App 设置 -16..+16 dB，Rust 侧硬削波）。
     *  speed=变速不变调（WSOLA），pitch=音高（半音，重采样变调后 WSOLA 回原速）。 */
    fun synth(ctx: Context, h: Long, text: String, lang: String,
              speed: Float, pitch: Float, voiceName: String? = null): FloatArray {
        val voiceName = voiceName ?: Settings.voice(ctx)
        Native.setVoice(h, voiceName)
        Native.setSpeaker(h, VoiceCatalog.speakerId(ctx, voiceName))
        val db = Settings.volume(ctx)
        return Native.synthesizeEx(h, text, lang, speed, pitch, db.toFloat())
    }

    fun setVoice(ctx: Context, name: String) {
        Settings.setVoice(ctx, name)
        val h = handle
        if (h != 0L) {
            Native.setVoice(h, name)
            Native.setSpeaker(h, VoiceCatalog.speakerId(ctx, name))
            runCatching { Native.preload(h) }
        }
    }

    fun debugText(h: Long, text: String): String =
        if (h == 0L || text.isBlank()) "" else runCatching { Native.debugText(h, text) }.getOrDefault("")

    fun readingHint(h: Long, text: String): String =
        if (h == 0L || text.isBlank()) "" else runCatching { Native.readingHint(h, text) }.getOrDefault("")

    fun setLight(ctx: Context, on: Boolean): Boolean {
        Settings.setLight(ctx, on)
        // 若引擎已加载则即时切换；否则下次 get() 时自动应用设置，避免 UI 线程阻塞加载。
        val h = handle
        if (h != 0L) {
            Native.setLight(h, on)
            runCatching { Native.preload(h) }
        }
        return on
    }

    fun setFrontLight(ctx: Context, on: Boolean): Boolean {
        Settings.setFrontLight(ctx, on)
        val h = handle
        if (h != 0L) {
            Native.setFrontLight(h, on)
            runCatching { Native.preload(h) }
        }
        return on
    }

    /** 用户设置（线程 / 语速 / 音高 / 音色），跨启动记忆。 */
    object Settings {
        private const val FILE = "aultts"
        fun prefs(ctx: Context) = ctx.getSharedPreferences(FILE, Context.MODE_PRIVATE)
        /** 0 = 自动（引擎里取 min(4, 核数)，8 设置统一封顶 4）。 */
        fun threads(ctx: Context) = prefs(ctx).getInt("threads", 0)
        /** 真实核数：UI 的线程上限，避免 8 线程压在 4 核上互相抢。 */
        fun cores() = Runtime.getRuntime().availableProcessors().coerceIn(1, 8)
        fun dark(ctx: Context) = prefs(ctx).getBoolean("dark", true)
        /** true=轻量模型；false=完整模型。全量/轻量单模式包固定对应模式，代码保留。 */
        fun light(ctx: Context) = when {
            BuildConfig.V6_LIGHT_ONLY -> true
            BuildConfig.V6_FULL_ONLY -> false
            else -> prefs(ctx).getBoolean("light_model", true)
        }
        fun setLight(ctx: Context, on: Boolean) {
            prefs(ctx).edit().putBoolean("light_model", on).apply()
        }
        /** 前端模型：true=轻量 Q8（frontend.bin），false=完整 FP32（frontend_full.bin）；
         *  light-only 包恒为 true，代码路径保留。 */
        fun frontLight(ctx: Context) =
            if (BuildConfig.M2_LIGHT_ONLY) true else prefs(ctx).getBoolean("front_light_model", true)
        fun setFrontLight(ctx: Context, on: Boolean) {
            prefs(ctx).edit().putBoolean("front_light_model", on).apply()
        }
        fun setDark(ctx: Context, on: Boolean) {
            prefs(ctx).edit().putBoolean("dark", on).apply()
        }
        fun speed(ctx: Context) = prefs(ctx).getFloat("speed", 1.0f)
        /** 音高（半音，0=原调；UI 步进 0.05）。 */
        fun pitch(ctx: Context) = prefs(ctx).getFloat("pitch", 0.0f)
        /** 音量增益 dB：-16..+16（0=原始；负=衰减，正=增益后硬削波 ±1）。 */
        fun volume(ctx: Context): Int {
            val p = prefs(ctx)
            if (p.contains("volume_gain_db")) {
                return p.getInt("volume_gain_db", 0).coerceIn(-16, 16)
            }
            // 旧版 volume_db 存的是衰减量（0..12，正值=更小），迁移为负增益。
            val old = p.getInt("volume_db", 0).coerceIn(0, 12)
            return -old
        }
        fun setVolume(ctx: Context, db: Int) {
            prefs(ctx).edit()
                .putInt("volume_gain_db", db.coerceIn(-16, 16))
                .remove("volume_db")
                .apply()
        }
        fun voice(ctx: Context): String {
            val saved = prefs(ctx).getString("voice_name", null)
            return if (VoiceCatalog.byName(ctx, saved) != null) saved!! else VoiceCatalog.defaultName(ctx)
        }
        fun save(ctx: Context, threads: Int, speed: Float, pitch: Float, voice: String) {
            prefs(ctx).edit().putInt("threads", threads).putFloat("speed", speed)
                .putFloat("pitch", pitch).putString("voice_name", voice).apply()
        }
        /** 恢复默认：两个轻量模型 + 默认线程/语速/音高/音色/音量/深色；不动保活。 */
        fun reset(ctx: Context) {
            prefs(ctx).edit()
                .putInt("threads", 0)
                .putFloat("speed", 1.0f)
                .putFloat("pitch", 0.0f)
                .putString("voice_name", VoiceCatalog.defaultName(ctx))
                .putInt("volume_gain_db", 0)
                .remove("volume_db")
                .putBoolean("light_model", true)
                .putBoolean("front_light_model", true)
                .putBoolean("dark", true)
                .apply()
        }
        fun setVoice(ctx: Context, name: String) {
            prefs(ctx).edit().putString("voice_name", name).apply()
        }

        fun keepalive(ctx: Context) = prefs(ctx).getBoolean("keepalive", false)
        fun setKeepalive(ctx: Context, on: Boolean) {
            prefs(ctx).edit().putBoolean("keepalive", on).apply()
        }
    }
}
