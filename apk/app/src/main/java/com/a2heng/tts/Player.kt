package com.a2heng.tts

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.SystemClock

/** 统一的 PCM 播放（MODE_STATIC），支持随时停止。 */
object Player {
    const val SR = 24000

    @Volatile private var track: AudioTrack? = null
    @Volatile private var playing = false

    val isPlaying: Boolean get() = playing

    fun play(pcm: FloatArray) {
        stop()
        val t = AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build()
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                    .setSampleRate(SR)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .build()
            )
            .setTransferMode(AudioTrack.MODE_STATIC)
            .setBufferSizeInBytes(pcm.size * 4)
            .build()
        track = t
        playing = true
        try {
            t.write(pcm, 0, pcm.size, AudioTrack.WRITE_BLOCKING)
            if (!playing) return
            t.play()
            val total = pcm.size * 1000L / SR
            var waited = 0L
            while (waited < total + 50 && playing) {
                SystemClock.sleep(50)
                waited += 50
            }
        } finally {
            stop()
        }
    }

    /** 立即停止并释放；没有在播也安全。 */
    fun stop() {
        playing = false
        val t = track
        track = null
        if (t != null) {
            runCatching { t.stop() }
            runCatching { t.release() }
        }
    }

    /** 合成并播放一段示例文本（变速 + 变调）。 */
    fun preview(ctx: android.content.Context, text: String, speed: Float, pitch: Float): String {
        val h = Engine.get(ctx)
        if (h == 0L) return "模型加载失败"
        Native.setThreads(Engine.Settings.threads(ctx))
        val pcm = Cpu.on(Cpu.allMask) {
            Engine.synth(ctx, h, text, "zh", speed, pitch)
        }
        if (pcm.isEmpty()) return "合成失败"
        play(pcm)
        return "ok"
    }
}
