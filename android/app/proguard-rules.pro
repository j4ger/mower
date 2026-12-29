# Mower R8 / ProGuard 规则：保护 UniFFI + JNA 反射桥与 JNI 签名，避免 Release 混淆后崩溃。

# 保留 UniFFI 0.29 生成的全部跨语言绑定与 FFI 结构体
-keep class uniffi.mower_core.** { *; }
-keep interface uniffi.mower_core.** { *; }
-keep enum uniffi.mower_core.** { *; }

# 保留 JNA 核心类型、本地接口与回调（JNA 运行期按字段名与反射顺序映射 C ABI）
-keep class com.sun.jna.** { *; }
-keep interface com.sun.jna.** { *; }
-keep class * implements com.sun.jna.Library { *; }
-keep class * implements com.sun.jna.Callback { *; }
-keep class * extends com.sun.jna.Structure {
    public *;
}
-keepclassmembers class * extends com.sun.jna.Structure {
    public <fields>;
    public <init>(...);
}
-keepclassmembers class * implements com.sun.jna.Structure$ByValue { *; }
-keepclassmembers class * implements com.sun.jna.Structure$ByReference { *; }

# 保留 JNA 注解与 Kotlin 元数据以保证 UniFFI 结构体字段反射顺序完整
-keepattributes *Annotation*,Signature,InnerClasses,EnclosingMethod,Exceptions

# 抑制 JNA 在 Android 上不使用的桌面 JDK AWT/Swing 引用告警
-dontwarn java.awt.**
-dontwarn javax.swing.**
-dontwarn com.sun.jna.**
