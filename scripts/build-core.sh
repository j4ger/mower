#!/usr/bin/env bash
# 交叉编译 Rust 核心（arm64-v8a，调试 Waydroid 可加 MOWER_BUILD_X86_64=1）并生成 UniFFI Kotlin 绑定。
# 产物落入 android/app/src/main/{jniLibs,java/uniffi}（均已 gitignore，构建 APK 前必跑）。
# 依赖：default devShell（cargo / cargo-ndk / NDK）。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CORE_DIR="$ROOT/core"
APP_MAIN="$ROOT/android/app/src/main"

cd "$CORE_DIR"

cargo build --release

cargo run --bin uniffi-bindgen -- generate \
  --library target/release/libmower_core.so \
  --language kotlin \
  --out-dir "$APP_MAIN/java"

# Android 15+ 要求全部 arm64-v8a .so 满足 16 KB 页对齐（PT_LOAD >= 0x4000），
# 显式传入链接参数以跨 NDK 版本结构性保底。
RUSTFLAGS="-C link-arg=-Wl,-z,max-page-size=16384 ${RUSTFLAGS:-}" \
  cargo ndk -t arm64-v8a -o "$APP_MAIN/jniLibs" build --release
if [[ "${MOWER_BUILD_X86_64:-0}" == "1" ]]; then
  cargo ndk -t x86_64 -o "$APP_MAIN/jniLibs" build --release
fi

echo "[build-core] 完成：jniLibs 与 Kotlin 绑定已就位，可在 android/ 下执行 ./gradlew assembleDebug"
