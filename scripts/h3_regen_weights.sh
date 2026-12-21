#!/usr/bin/env bash
# Open-H3-Regenerate 权重下载（共约 20GB，不入库）。在宿主机上运行：bash scripts/h3_regen_weights.sh
# 可选参数：--fast-vae-only  只下 fast VAE（6.5GB）
# 环境变量（键见 .env.template）：
#   MODEL_ROOT    权重根目录，默认 /data1/models；文件落在 <MODEL_ROOT>/MiniMax-H3/{vae,loras}
#   HF_ENDPOINT   下载源，默认官方源；国内网络设 https://hf-mirror.com
# 已存在的文件跳过；中断后重跑会续传（*.part）。
set -euo pipefail

MODEL_ROOT="${MODEL_ROOT:-/data1/models}"
HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
MODELS="$MODEL_ROOT/MiniMax-H3"
REPO=Efficient-Large-Model/Open-H3-Regenerate-2K
FAST_VAE_ONLY=0
[ "${1:-}" = "--fast-vae-only" ] && FAST_VAE_ONLY=1

mkdir -p "$MODELS/vae" "$MODELS/loras"
get() {  # get <仓库内路径> <目标目录>
  local out="$2/$(basename "$1")"
  if [ -s "$out" ] && [ ! -e "$out.part" ]; then echo "已存在: $out"; return; fi
  rm -f "$out.part"
  curl -fL --retry 5 -C - --progress-bar -o "$out.part" "$HF_ENDPOINT/$REPO/resolve/main/$1"
  mv "$out.part" "$out"
  echo "已下载: $out ($(du -BG "$out" | cut -f1))"
}

get vae_fast/fast_h3_vae_noncausal_24l.safetensors "$MODELS/vae"
if [ "$FAST_VAE_ONLY" = 0 ]; then
  get lora/open_h3_regenerate_2k_lora.safetensors "$MODELS/loras"
  get lora/sharp_curve_branches.safetensors "$MODELS/loras"
fi
ls -la "$MODELS/vae" "$MODELS/loras"
