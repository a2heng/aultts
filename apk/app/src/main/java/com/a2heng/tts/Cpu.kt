package com.a2heng.tts

import java.io.File

/**
 * CPU affinity helper: optionally restrict synthesis to the lowest-frequency
 * core cluster; returns 0 when topology cannot be read (no restriction).
 */
object Cpu {
    /** Mask for the lowest-frequency core cluster; 0 means unrestricted. */
    val smallMask: Long by lazy { compute() }
    val allMask: Long by lazy {
        val n = File("/sys/devices/system/cpu").list()?.count { it.matches(Regex("cpu\\d+")) } ?: 0
        if (n <= 0) 0L else (1L shl n) - 1
    }

    private fun compute(): Long {
        val freqs = HashMap<Int, Long>()
        for (i in 0 until 64) {
            val f = File("/sys/devices/system/cpu/cpu$i/cpufreq/cpuinfo_max_freq")
            if (!f.exists()) continue
            freqs[i] = f.readText().trim().toLongOrNull() ?: continue
        }
        if (freqs.size <= 1) return 0L
        val groups = freqs.values.toSortedSet()
        if (groups.size == 1) return 0L
        val lowest = groups.first()
        return freqs.filterValues { it == lowest }.keys.fold(0L) { m, c -> m or (1L shl c) }
    }

    /** 在 [mask] 上跑 [block]；结束后恢复成全核。mask = 0 表示不限制。 */
    inline fun <T> on(mask: Long, block: () -> T): T {
        if (mask == 0L) return block()
        Native.setAffinity(mask)
        try {
            return block()
        } finally {
            Native.setAffinity(allMask)
        }
    }
}
