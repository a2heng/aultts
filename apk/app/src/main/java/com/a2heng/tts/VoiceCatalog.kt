package com.a2heng.tts

import android.content.Context

/** 说话人表（唯一标识就是名字，如 NV1 / 后续 NAN1）。 */
object VoiceCatalog {
    data class Voice(val name: String, val language: String, val speakerId: Int = 0) {
        val zh: Boolean get() = !language.lowercase().startsWith("en")
        val label: String get() = "$name · ${if (zh) "中文" else "English"}"
    }

    @Volatile private var cache: List<Voice>? = null

    fun get(ctx: Context): List<Voice> {
        cache?.let { return it }
        synchronized(this) {
            cache?.let { return it }
            // 多说话人模型：NV1=speaker 0，NAN1=speaker 1；点击说话人名字即可轮换。
            // 说话人的号就是名字本身；speakerId 传给 Rust 后端。
            // 人声滤镜按音色名在 Rust dsp::voice_profile 中维护。
            val list = listOf(
                Voice("NV1", "zh_CN", 0),
                Voice("NAN1", "zh_CN", 1),
            )
            cache = list
            return list
        }
    }

    fun defaultName(ctx: Context): String = get(ctx).first().name

    fun byName(ctx: Context, name: String?): Voice? = get(ctx).firstOrNull { it.name == name }

    fun speakerId(ctx: Context, name: String?): Int = byName(ctx, name)?.speakerId ?: 0
}
