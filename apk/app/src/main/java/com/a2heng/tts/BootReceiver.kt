package com.a2heng.tts

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent

/** 开机后如果用户开过保活，就把前台服务拉起来。 */
class BootReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        if (intent.action != Intent.ACTION_BOOT_COMPLETED) return
        if (!Engine.Settings.keepalive(context)) return
        runCatching {
            context.startForegroundService(Intent(context, KeepAliveService::class.java))
        }
    }
}
