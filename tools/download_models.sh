#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="$PWD/.tmp/hf-home"
export HF_XET_HIGH_PERFORMANCE=1
hf=.venv/bin/hf

files=(
  "lmstudio-community/Qwen3.8-27B-GGUF Qwen3.8-27B-Q4_K_M.gguf"
  "mlx-community/Qwen3.8-27B-4bit config.json"
  "mlx-community/Qwen3.8-27B-4bit generation_config.json"
  "mlx-community/Qwen3.8-27B-4bit chat_template.jinja"
  "mlx-community/Qwen3.8-27B-4bit tokenizer.json"
  "mlx-community/Qwen3.8-27B-4bit tokenizer_config.json"
  "mlx-community/Qwen3.8-27B-4bit model.safetensors.index.json"
  "mlx-community/Qwen3.8-27B-4bit model-00001-of-00003.safetensors"
  "mlx-community/Qwen3.8-27B-4bit model-00002-of-00003.safetensors"
  "mlx-community/Qwen3.8-27B-4bit model-00003-of-00003.safetensors"
  "mlx-community/Qwen3.8-27B-MTP-4bit config.json"
  "mlx-community/Qwen3.8-27B-MTP-4bit model.safetensors.index.json"
  "mlx-community/Qwen3.8-27B-MTP-4bit model.safetensors"
  "ggml-org/Qwen3.8-27B-GGUF dflash-Qwen3.8-27B-Q8_0.gguf"
  "ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf"
  "ggml-org/Inkling-2-Mini-GGUF Inkling-2-Mini-IQ4_NL.gguf"
  "unsloth/Inkling-2-Mini-GGUF dspark-Inkling-2-Mini-Q8_0.gguf"
  "thinkingmachines/Inkling-2-Mini config.json"
  "thinkingmachines/Inkling-2-Mini generation_config.json"
  "thinkingmachines/Inkling-2-Mini hf_quant_config.json"
  "thinkingmachines/Inkling-2-Mini chat_template.jinja"
  "thinkingmachines/Inkling-2-Mini tokenizer.json"
  "thinkingmachines/Inkling-2-Mini tokenizer_config.json"
  "thinkingmachines/Inkling-2-Mini special_tokens_map.json"
  "thinkingmachines/Inkling-2-Mini model.safetensors.index.json"
  "thinkingmachines/Inkling-2-Mini model-00001-of-00001.safetensors"
  "thinkingmachines/Inkling-2-Mini mtp.safetensors"
)

for entry in "${files[@]}"; do
  repo=${entry% *}
  name=${entry#* }
  dir="models/${repo//\//__}"
  echo "[download] $repo/$name"
  "$hf" download "$repo" "$name" --local-dir "$dir" > /dev/null
  meta=$(curl -sfL "https://huggingface.co/api/models/$repo/paths-info/main" --data-urlencode "paths=$name")
  sha=$(printf '%s' "$meta" | python3 -c 'import json,sys; d=json.load(sys.stdin)[0]; print((d.get("lfs") or {}).get("oid", ""))')
  if [ -n "$sha" ]; then
    got=$(shasum -a 256 "$dir/$name" | cut -d' ' -f1)
    if [ "$got" != "$sha" ]; then
      echo "[sha256 mismatch] $dir/$name: $got != $sha" >&2
      exit 1
    fi
    echo "[sha256 ok] $dir/$name"
  fi
done
echo "[done]"
