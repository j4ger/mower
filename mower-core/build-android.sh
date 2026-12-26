#!/usr/bin/env bash
# 交叉编译 aarch64 Rust 核 + 生成 UniFFI Kotlin 绑定，产物进 app/（gitignore，构建前须先跑本脚本）。
# 依赖：nix develop（default shell 提供 cargo / cargo-ndk / NDK）。
set -euo pipefail
cd "$(dirname "$0")"
# workspace 共享根 target；这里固定回 crate 本地 target，保持产物路径稳定
export CARGO_TARGET_DIR="$PWD/target"

cargo build --release

cargo run --bin uniffi-bindgen -- generate \
  --library target/release/libmower_core.so \
  --language kotlin \
  --out-dir ../app/src/main/java

cargo ndk -t arm64-v8a -o ../app/src/main/jniLibs build --release
if [[ "${MOWER_BUILD_X86_64:-0}" == "1" ]]; then
  cargo ndk -t x86_64 -o ../app/src/main/jniLibs build --release
fi

echo "[build-android] 完成：jniLibs 与 Kotlin 绑定已就位，可在 app/ 下执行 ./gradlew assembleDebug"
