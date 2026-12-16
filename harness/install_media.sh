#!/bin/bash
# Usage: harness/install_media.sh [private-media-directory]   (macOS arm64)
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd -P)"
target="${1:-$here/../../dsh/media}"
version=1.9.6
stamp=".whisper-cli-$version.sha256"
model=ggml-large-v3-turbo-q5_0.bin
vad=ggml-silero-v6.2.0.bin

die() { echo "$*" >&2; exit 1; }
[[ $# -le 1 ]] || die "Usage: $0 [private-media-directory]"
[[ "$(uname -s)-$(uname -m)" == Darwin-arm64 ]] || die "Requires macOS arm64"
for tool in cmake ffmpeg ffprobe; do
  command -v "$tool" >/dev/null || die "缺少 $tool。请先安装 CMake 和 FFmpeg（含 ffprobe），并加入 PATH。"
done
unset HTTP_PROXY HTTPS_PROXY FTP_PROXY ALL_PROXY NO_PROXY http_proxy https_proxy ftp_proxy all_proxy no_proxy
[[ ! -L "$target" ]] || die "拒绝安装到符号链接 $target"
mkdir -p "$target"
target="$(cd "$target" && pwd -P)"
for file in "$model" "$vad" whisper-cli "$stamp" dsv41-sound; do
  [[ ! -L "$target/$file" && ( ! -e "$target/$file" || -f "$target/$file" ) ]] ||
    die "拒绝替换非普通文件 $target/$file"
done
work="$(mktemp -d "$target/.media-install.XXXXXXXX")"
trap 'rm -rf -- "$work"' EXIT
cd "$work"

fetch() {
  local file="$1" url="$2" sha="$3" interfaces
  if [[ "$file" == *.bin && -f "$target/$file" &&
        "$(cd "$target" && shasum -a 256 "$file")" == "$sha  $file" ]]; then
    return
  fi
  interfaces="$(/sbin/ifconfig)" || die "无法确认网络，已停止下载"
  [[ "$interfaces" != *"inet 172.20.10."* ]] || die "请先切离 iPhone 热点"
  curl -q --noproxy '*' --proto '=https' -fSL --retry 3 "$url" -o "$file"
  echo "$sha  $file" | shasum -a 256 -c -
}

if [[ ! -x "$target/whisper-cli" || ! -f "$target/$stamp" ||
      "$(cd "$target" && shasum -a 256 whisper-cli)" != "$(cat "$target/$stamp")" ]]; then
  fetch whisper.tar.gz "https://codeload.github.com/ggml-org/whisper.cpp/tar.gz/refs/tags/v$version" \
    7ab15dc88022d2425ad94dcffd8abbf1b6d7018089b4e48d6b40780738e0b445
  tar -xzf whisper.tar.gz
  cmake -S "whisper.cpp-$version" -B build -DCMAKE_BUILD_TYPE=Release \
    -DWHISPER_BUILD_TESTS=OFF -DWHISPER_BUILD_SERVER=OFF -DGGML_METAL=ON \
    -DGGML_METAL_EMBED_LIBRARY=ON -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=ON
  cmake --build build -j 6 --target whisper-cli
  mv build/bin/whisper-cli .
  ./whisper-cli --version
  shasum -a 256 whisper-cli > "$stamp"
fi
fetch "$model" "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/$model" \
  394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2
fetch "$vad" "https://huggingface.co/ggml-org/whisper-vad/resolve/9ffd54a1e1ee413ddf265af9913beaf518d1639b/$vad" \
  2aa269b785eeb53a82983a20501ddf7c1d9c48e33ab63a41391ac6c9f7fb6987

if [[ ! -x "$target/dsv41-sound" || "$here/dsv41_sound.swift" -nt "$target/dsv41-sound" ]]; then
  # Audio event detection uses Apple's built-in classifier. Speech recognition
  # and frame extraction remain usable if this optional component isn't available.
  if ! xcrun swiftc -O "$here/dsv41_sound.swift" -o dsv41-sound; then
    rm -f dsv41-sound
    echo "声音分类器编译失败，仍可使用语音转写和视频抽帧。" >&2
  fi
fi

# All checks passed. Publish by same-volume rename, with the CLI last.
for file in "$model" "$vad" "$stamp" dsv41-sound whisper-cli; do
  if [[ -f "$file" ]]; then mv -f "$file" "$target/$file"; fi
done
echo "whisper.cpp $version + large-v3-turbo + Silero VAD → $target"
if [[ -x "$target/dsv41-sound" ]]; then echo "Apple SoundAnalysis → $target/dsv41-sound"; fi
