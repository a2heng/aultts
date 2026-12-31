package com.a2heng.tts

import android.app.Activity
import android.content.Intent
import android.os.Bundle
import android.speech.tts.TextToSpeech

/**
 * 系统（尤其 Huawei / HarmonyOS 4 以前的 TTS 设置）会发
 * `android.speech.tts.engine.CHECK_TTS_DATA` 来确认引擎的数据是否可用。
 * 不声明这个 Activity 时，有的系统会直接把引擎标成“未安装”或从列表里禁用。
 *
 * 我们的语音数据都打包在 APK 里，所以固定返回 PASS，并列出可用语言。
 */
class CheckTtsData : Activity() {
    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        val available = ArrayList<String>()
        available.add("zho-CHN")
        available.add("eng-USA")
        val result = Intent()
            .putStringArrayListExtra(TextToSpeech.Engine.EXTRA_AVAILABLE_VOICES, available)
            .putStringArrayListExtra(TextToSpeech.Engine.EXTRA_UNAVAILABLE_VOICES, ArrayList<String>())
        setResult(TextToSpeech.Engine.CHECK_VOICE_DATA_PASS, result)
        finish()
    }
}
