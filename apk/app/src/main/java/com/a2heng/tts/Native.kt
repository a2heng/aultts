package com.a2heng.tts

/** tts-capi 的 JNI 绑定（全部 Kotlin，无 Java）。 */
class Native private constructor() {
    companion object {
        init {
            System.loadLibrary("a2heng_tts_capi")
        }

        @JvmStatic external fun loadAssets(am: android.content.res.AssetManager): Long
        @JvmStatic external fun free(handle: Long)
        @JvmStatic external fun synthesize(handle: Long, text: String, lang: String): FloatArray
        @JvmStatic external fun synthesizeEx(
            handle: Long, text: String, lang: String, speed: Float, pitch: Float,
            volumeDb: Float,
        ): FloatArray
        /** 调试输出：最接近解码输入的最终表面拼音 + 分词。 */
        @JvmStatic external fun debugText(handle: Long, text: String): String

        /** 加载/刷新 APK 用户补充 G2PW gate（word<TAB>reading TSV；空路径=仅内嵌表）。 */
        @JvmStatic external fun setUserGate(handle: Long, path: String)
        /** 用户词典左侧输入自动补全：返回模型/当前 gate 的读音串（如 tui4 hei1 su4）。 */
        @JvmStatic external fun readingHint(handle: Long, text: String): String

        /** `name	language
…`；空串（单说话人引擎未实现音色表）。 */
        @JvmStatic external fun voices(handle: Long): String
        /** 设置推理线程数：0=自动（min(4, 核数)），1/2/4 有效；8 会被统一封顶到 4。 */
        @JvmStatic external fun setThreads(n: Int)
        /** 当前音色名（NV1 / NAN1），用于每音色独立滤镜；不暴露用户开关。 */
        @JvmStatic external fun setVoice(handle: Long, voice: String)
        /** 当前说话人 ID（NV1=0，NAN1=1）。 */
        @JvmStatic external fun setSpeaker(handle: Long, id: Int)
        /** 后端权重：true=轻量（Q8 + SIMD），false=完整（FP32 + SIMD）。 */
        @JvmStatic external fun setLight(handle: Long, light: Boolean)
        /** M2 模型权重：true=轻量（Q8 + SIMD），false=完整（FP32 + SIMD）。 */
        @JvmStatic external fun setFrontLight(handle: Long, light: Boolean)
        /** 预加载当前音色/模式对应的 V6 与 M2 权重（切换后立即调用，避免计入下一次合成耗时）。 */
        @JvmStatic external fun preload(handle: Long)
        @JvmStatic external fun setAffinity(mask: Long): Int

        /** 调试用：在引擎初始化前注入环境变量（TTS_PROF / TTS_F32 / TTS_TILES …）。 */
        @JvmStatic external fun setEnv(k: String, v: String)

        /** 用引擎自己的规则分句，返回以 \n 分隔的句子。 */
        @JvmStatic external fun splitText(handle: Long, text: String): String

        /** 打断当前合成（系统 onStop / 新请求抢占）。 */
        @JvmStatic external fun cancel()
    }
}
