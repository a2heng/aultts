# aultts release shrink rules.
# Keep all app classes (JNI entry points / manifest components / small UI helpers).
-keep class com.a2heng.tts.** { *; }
-keepclasseswithmembernames class * {
    native <methods>;
}
# Keep AndroidX Activity Result bridge used by UserDictActivity SAF import/export.
-keep class androidx.activity.** { *; }
-dontwarn kotlinx.coroutines.**
