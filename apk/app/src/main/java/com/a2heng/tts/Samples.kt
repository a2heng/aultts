package com.a2heng.tts

import android.content.Context
import org.json.JSONArray

/**
 * 预置示例文本：从 assets/samples.json 加载（数字 / 多音 / 英文 / 长句 4 类），
 * 点分类按钮随机抽一条。
 */
object Samples {
    data class Cat(val name: String, val samples: List<String>)

    @Volatile
    private var loaded = false

    var categories: List<Cat> = emptyList()
        private set

    fun load(ctx: Context) {
        if (loaded) return
        categories = runCatching {
            val txt = ctx.assets.open("samples.json").bufferedReader().use { it.readText() }
            val arr = JSONArray(txt)
            (0 until arr.length()).map { i ->
                val o = arr.getJSONObject(i)
                val a = o.getJSONArray("samples")
                Cat(o.getString("name"), (0 until a.length()).map { a.getString(it) })
            }
        }.getOrElse { emptyList() }
        loaded = true
    }

    // 每个分类记住上一次抽到的句子；随机时从其余句子里选，保证连续点击不会抽到同一个。
    private val lastByCategory = HashMap<String, String>()

    @Synchronized
    fun random(category: String): String {
        val list = categories.firstOrNull { it.name == category }?.samples ?: return ""
        if (list.isEmpty()) return ""
        if (list.size == 1) return list[0]
        val prev = lastByCategory[category]
        val pool = if (prev == null) list else list.filter { it != prev }.ifEmpty { list }
        val picked = pool.random()
        lastByCategory[category] = picked
        return picked
    }
}
