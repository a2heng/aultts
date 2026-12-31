package com.a2heng.tts

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.os.IBinder

/**
 * 常驻前台服务：让进程和引擎一直热着，系统 TTS 随时可用，
 * 也避免被厂商省电策略在息屏后回收。通知常驻、可点回 App。
 */
class KeepAliveService : Service() {
    override fun onCreate() {
        super.onCreate()
        running = true
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(
            NotificationChannel(CHANNEL, "后台保活", NotificationManager.IMPORTANCE_LOW).apply {
                description = "保持 TTS 引擎随时可用"
                setShowBadge(false)
            }
        )
        val pi = PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        val n = Notification.Builder(this, CHANNEL)
            .setContentTitle("aultts 运行中")
            .setContentText("引擎保持热态 · 点按返回 App")
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setOngoing(true)
            .setContentIntent(pi)
            .build()
        startForeground(NOTIF_ID, n)
        // 预热：后台把模型读进来（0.4 s），第一次朗读不用等
        Thread { Engine.get(applicationContext) }.start()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int = START_STICKY

    override fun onDestroy() {
        running = false
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    companion object {
        @Volatile var running = false
        private const val CHANNEL = "aultts-keepalive"
        private const val NOTIF_ID = 1001
    }
}
