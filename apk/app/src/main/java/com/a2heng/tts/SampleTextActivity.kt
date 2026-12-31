package com.a2heng.tts

import android.app.Activity
import android.content.Intent
import android.os.Bundle
import android.speech.tts.TextToSpeech

/**
 * 有些系统（老 Huawei / 第三方 TTS 客户端）不是 bind 服务，而是发
 * `android.speech.tts.engine.GET_SAMPLE_TEXT` 这个 Activity intent 来取试听文本。
 * 这里按语言返回一句示例文本。
 */
class SampleTextActivity : Activity() {
    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        val lang = (intent?.getStringExtra("language")
            ?: intent?.getStringExtra("lang")
            ?: intent?.getStringExtra("locale")
            ?: "zho").lowercase()
        val sample = if (lang.startsWith("en")) {
            "This is a sample of the selected voice."
        } else {
            "今天天气不错，我们出去走走吧。"
        }
        setResult(RESULT_OK, Intent().putExtra(TextToSpeech.Engine.EXTRA_SAMPLE_TEXT, sample))
        finish()
    }
}
