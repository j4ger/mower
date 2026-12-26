{
  description = ''
    除草机（Mower）— 明日方舟日常自动化 Bot。

    定位：工具版本宪法。flake 只锁定各 devShell 的工具版本，
    构建保持 cargo / gradlew / uv 原生形态，Nix 不参与构建过程。
  '';

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs = { self, nixpkgs, rust-overlay }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" ];
    in
    {
      devShells = nixpkgs.lib.genAttrs systems (system:
      let
        pkgs = import nixpkgs {
          inherit system;
          overlays = [ rust-overlay.overlays.default ];
          config = {
            android_sdk.accept_license = true;
            allowUnfree = true;
          };
        };
        inherit (pkgs) lib;

        androidTargetTriple = "aarch64-linux-android";
        androidSdkVersion = "35";
        androidBuildToolsVersion = "35.0.0";
        androidNdkVersion = "27.1.12297006";

        # SDK/NDK 组合：default 与 android 两个 shell 引用同一 store path，只下载一次。
        # 真机 Only —— 不含模拟器与系统镜像。
        androidSdkPackages = pkgs.androidenv.composeAndroidPackages {
          platformVersions = [ androidSdkVersion ];
          buildToolsVersions = [ androidBuildToolsVersion ];
          includeNDK = true;
          ndkVersions = [ androidNdkVersion ];
          includeEmulator = false;
          includeSystemImages = false;
          includeSources = false;
        };
        androidHome = "${androidSdkPackages.androidsdk}/libexec/android-sdk";
        androidNdkHome = "${androidHome}/ndk/${androidNdkVersion}";

        rustToolchain = pkgs.rust-bin.stable.latest.default.override {
          extensions = [ "rust-src" "rust-analyzer" "clippy" "rustfmt" ];
          # aarch64-linux-android 为真机目标；x86_64-linux-android 仅用于宿主机 Waydroid 本地联调（绕过 libndk JNA 崩溃）
          targets = [ androidTargetTriple "x86_64-linux-android" ];
        };
      in
      {
        # Rust 核心：core/ 本地开发/单测 + cargo-ndk 交叉构建 + adb
        default = pkgs.mkShell {
            name = "mower-core-dev";
            packages = [
              rustToolchain
              pkgs.cargo-ndk
              pkgs.cocogitto
              androidSdkPackages.androidsdk
            ];
            shellHook = ''
              export ANDROID_HOME=${androidHome}
              export ANDROID_NDK_HOME=${androidNdkHome}
              export PATH="$ANDROID_HOME/platform-tools:$PATH"
              echo "[mower] core shell: rust $(rustc --version) / cargo-ndk $(cargo ndk --version 2>/dev/null | cut -d' ' -f1) / SDK ${androidSdkVersion} + NDK ${androidNdkVersion}"
            '';
          };

          # Android 壳：JDK17 + SDK + adb，构建在 android/ 下走 ./gradlew 原生流程
          android = pkgs.mkShell {
            name = "mower-android";
            packages = [
              pkgs.jdk17
              androidSdkPackages.androidsdk
            ];
            shellHook = ''
              export JAVA_HOME=${pkgs.jdk17}
              export ANDROID_HOME=${androidHome}
              export PATH="$JAVA_HOME/bin:$ANDROID_HOME/platform-tools:$PATH"
              echo "[mower] android shell: JDK ${pkgs.jdk17.version} / SDK ${androidSdkVersion} / adb $($ANDROID_HOME/platform-tools/adb version | head -n1 | awk '{print $NF}')"
            '';
          };

          # 训练：Python + uv + ffmpeg；PyTorch/CUDA 走 ml/training/.venv，不进 Nix。
          # NixOS 上需 LD_LIBRARY_PATH 让 pip 装的二进制（CUDA/OpenCV 等）找到系统共享库。
          training = pkgs.mkShell {
            name = "mower-training";
            packages = [
              pkgs.python312
              pkgs.uv
              pkgs.ffmpeg
            ];
            shellHook = ''
              # pip 装的 torch/opencv 等需要系统驱动库（libcuda）、X 组件与编译器运行时
              export LD_LIBRARY_PATH="/run/opengl-driver/lib:${lib.makeLibraryPath (with pkgs; [
                stdenv.cc.cc zlib libxcb libx11 libxau libxdmcp
                libGL glib
              ])}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
              echo "[mower] training shell: python ${pkgs.python312.version} / uv $(uv --version | awk '{print $2}')（PyTorch 在 ml/training/ 内 uv venv 安装）"
            '';
        };

          # 数据采集：Python + uv + adb（供 Waydroid / 真机视觉采集与 MCP Server 使用；
          # 如需无头嵌套合成器，直接使用宿主机系统的 weston）
          collector = pkgs.mkShell {
            name = "mower-collector";
            packages = [
              pkgs.python312
              pkgs.uv
              pkgs.android-tools
            ];
            shellHook = ''
              export LD_LIBRARY_PATH="${lib.makeLibraryPath (with pkgs; [
                stdenv.cc.cc zlib libxcb libx11 libxau libxdmcp libGL glib
              ])}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
              echo "[mower] collector shell: python ${pkgs.python312.version} / uv $(uv --version | awk '{print $2}') / adb $(adb --version | head -n1 | awk '{print $NF}')"
            '';
          };
      });
    };
}
