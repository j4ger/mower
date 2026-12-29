plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "dev.j4ger.mower"
    compileSdk = 35
    // devshell SDK（androidenv）只读且已含 35.0.0；不指定则 AGP 会尝试向只读目录安装默认版本
    buildToolsVersion = "35.0.0"

    defaultConfig {
        applicationId = "dev.j4ger.mower"
        minSdk = 24
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0"
    }

    buildTypes {
        debug {
            ndk {
                // debug 包兼容 x86_64 供 Waydroid 本地联调；release 保持纯真机 arm64-v8a
                abiFilters += listOf("arm64-v8a", "x86_64")
            }
        }
        release {
            ndk {
                abiFilters += listOf("arm64-v8a")
            }
            isMinifyEnabled = false
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
    buildFeatures {
        compose = true
    }
    packaging {
        resources.excludes += "/META-INF/{AL2.0,LGPL2.1}"
    }
}

dependencies {
    // UniFFI 生成的 Kotlin 绑定依赖 JNA（5.15.0+ 提供 Android 15 16 KB 页对齐 libjnidispatch.so）
    implementation("net.java.dev.jna:jna:5.15.0@aar")
    // ADR-0005 / ADR-0001：官方 16 KB 对齐 ONNX Runtime（供 Rust ort load-dynamic 动态加载）
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")

    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
    implementation("androidx.activity:activity-compose:1.9.3")
    implementation(platform("androidx.compose:compose-bom:2024.10.01"))
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.compose.material3:material3")
}
