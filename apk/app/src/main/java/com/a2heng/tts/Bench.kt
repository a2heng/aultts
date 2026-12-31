package com.a2heng.tts

import android.content.Context
import android.util.Log
import java.io.File
import java.io.FileOutputStream

/**
 * 无界面跑分：`adb shell am start -n com.a2heng.tts/.MainActivity --es bench 1`
 * 读取 extras: text / threads / loops，加载一次后逐次计时并打日志。
 * 结果行以 `RESULT` 开头。
 */
object Bench {
    private const val TAG = "aultts"
    private const val SR = 24000

    fun run(ctx: Context, text: String, threads: Int, loops: Int, lowPow: Boolean = false, mask: Long = 0, cancelAfterMs: Long = 0, env: String? = null, speed: Float = 1f, pitch: Float = 0f, light: Boolean = true, volumeDb: Int = 0, voice: String? = null, speaker: Int? = null) {
        // 调试开关：env="K=V,K2=V2"，必须在引擎第一次使用前注入；结束恢复 "0"，避免残留到 UI 试听。
        val envPairs = env?.split(',')?.filter { it.contains('=') }?.map {
            val (k, v) = it.split('=', limit = 2)
            k.trim() to v.trim()
        } ?: emptyList()
        envPairs.forEach { (k, v) -> Native.setEnv(k, v) }
        Thread {
            try {
                Log.i(TAG, "bench start text=${text.length}字 threads=$threads loops=$loops speed=$speed pitch=$pitch volume=$volumeDb")
                var t0 = System.currentTimeMillis()
                val handle = Native.loadAssets(ctx.assets)
                val loadMs = System.currentTimeMillis() - t0
                if (handle == 0L) {
                    Log.i(TAG, "RESULT bench load failed")
                    return@Thread
                }
                Log.i(TAG, "bench engine loaded h=$handle ${loadMs}ms")
                Native.setLight(handle, light)
                Native.setThreads(threads)
                val benchVoice = voice ?: "NV1"
                val benchSpeaker = speaker ?: if (benchVoice == "NAN1") 1 else 0
                Native.setVoice(handle, benchVoice)
                Native.setSpeaker(handle, benchSpeaker)
                if (mask != 0L) Native.setAffinity(mask)
                // 预热一次（页缓存 / JIT / 分配器）
                var pcm = Native.synthesizeEx(handle, text, "zh", speed, pitch, volumeDb.toFloat())
                if (pcm.isEmpty()) {
                    Log.i(TAG, "RESULT bench synth failed")
                    Native.free(handle)
                    return@Thread
                }
                Log.i(TAG, "bench warmup done samples=${pcm.size}")
                val audio = pcm.size / SR.toDouble()
                if (cancelAfterMs > 0) {
                    Thread {
                        Thread.sleep(cancelAfterMs)
                        Native.cancel()
                        Log.i(TAG, "cancel sent after ${cancelAfterMs} ms")
                    }.start()
                }
                val times = LongArray(loops)
                val oldPrio = android.os.Process.getThreadPriority(android.os.Process.myTid())
                if (lowPow) android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_BACKGROUND)
                val cpu0 = android.os.Process.getElapsedCpuTime()
                val wall0 = System.currentTimeMillis()
                for (i in 0 until loops) {
                    t0 = System.currentTimeMillis()
                    pcm = Native.synthesizeEx(handle, text, "zh", speed, pitch, volumeDb.toFloat())
                    times[i] = System.currentTimeMillis() - t0
                }
                val wallMs = (System.currentTimeMillis() - wall0).toDouble()
                val cpuMs = (android.os.Process.getElapsedCpuTime() - cpu0).toDouble()
                if (lowPow) android.os.Process.setThreadPriority(oldPrio)
                times.sort()
                val min = times.first()
                val med = times[times.size / 2].toDouble()
                val mean = times.average()
                Log.i(TAG, String.format(
                    "RESULT bench threads=%d light=%s lowpow=%s mask=%d loops=%d speed=%.1f pitch=%+.1f volume_db=%d load=%d ms min=%d med=%.1f mean=%.1f max=%d audio=%.2f rtf_min=%.4f rtf_med=%.4f samples=%d",
                    threads, light, lowPow, mask, loops, speed, pitch, volumeDb, loadMs, min, med, mean, times.last(), audio,
                    min / 1000.0 / audio, med / 1000.0 / audio, pcm.size
                ) + String.format(
                    " cpu_per_call=%.1f wall_per_call=%.1f cores=%.2f cpu_ms_per_audio_s=%.1f",
                    cpuMs / loops, wallMs / loops, cpuMs / wallMs, cpuMs / loops / audio
                ))
                Native.free(handle)
            } catch (e: Throwable) {
                Log.i(TAG, "RESULT bench error $e")
            } finally {
                envPairs.forEach { (k, _) -> Native.setEnv(k, "0") }
            }
        }.start()
    }
}

/** 用系统默认 TTS（系统 TTS）跑同一句话，逐次计时。 */
object BenchSystem {
    private const val TAG = "aultts"

    fun run(ctx: Context, text: String, loops: Int, rate: Int = 100, pitch: Int = 100, engineName: String? = null) {
        var tts: android.speech.tts.TextToSpeech? = null
        var t0 = 0L
        var done = 0

        fun startOne(c: Context, e: android.speech.tts.TextToSpeech, t: String) {
            val out = File(c.cacheDir, "sys.wav")
            if (out.exists()) out.delete()
            t0 = System.currentTimeMillis()
            e.synthesizeToFile(t, android.os.Bundle(), out, "bench-$done")
        }

        tts = android.speech.tts.TextToSpeech(ctx, { status ->
            if (status != android.speech.tts.TextToSpeech.SUCCESS) {
                Log.i(TAG, "RESULT system init failed $status")
                return@TextToSpeech
            }
            val engine = tts!!
            engine.setSpeechRate(rate / 100f)
            engine.setPitch(pitch / 100f)
            val vs = runCatching { engine.voices }.getOrNull()
            Log.i(TAG, "system engine=${engine.defaultEngine} voice=${engine.defaultVoice} rate=$rate pitch=$pitch requested=$engineName")
            Log.i(TAG, "system voices=${vs?.size} " +
                vs?.joinToString { "${it.name}@${it.locale}" }.orEmpty())
            engine.setOnUtteranceProgressListener(object : android.speech.tts.UtteranceProgressListener() {
                override fun onStart(id: String?) {}
                override fun onError(id: String?) { Log.i(TAG, "RESULT system error") }
                override fun onDone(id: String?) {
                    val ms = System.currentTimeMillis() - t0
                    val f = File(ctx.cacheDir, "sys.wav")
                    val audio = maxOf(0L, f.length() - 44) / 48000.0
                    Log.i(TAG, String.format(
                        "RESULT system synth %d ms audio %.2f s rtf %.4f bytes %d",
                        ms, audio, ms / 1000.0 / audio, f.length()
                    ))
                    done++
                    if (done < loops) startOne(ctx, engine, text) else Log.i(TAG, "RESULT system done loops=$loops")
                }
            })
            startOne(ctx, engine, text)
        }, engineName)
    }
}
