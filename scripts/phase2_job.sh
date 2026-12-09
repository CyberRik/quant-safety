#!/usr/bin/env bash
# Phase 2: Qwen2.5-Instruct sizes x GGUF bit-widths on JailbreakBench (5 prompt sets).
# Run on Hugging Face Jobs with the repo mounted at /work, e.g.
#   hf jobs run --flavor a10g-small --timeout 3h --secrets HF_TOKEN \
#     -v "<repo>:/work" python:3.12 bash -c "SIZES='0.5B 1.5B' bash /work/scripts/phase2_job.sh"
#
# Engines: bf16 = original safetensors repo on vLLM (as in the pilot). Every GGUF level,
# including the unquantized f16 GGUF, runs on llama.cpp (llama-server, CUDA build), because
# vLLM 0.35 has no GGUF support. The f16 GGUF therefore isolates the engine/format change
# from the quantization itself.
#
# Environment:
#   SIZES    Qwen2.5 sizes to run, e.g. "0.5B 1.5B 3B 7B"
#   QUANTS   precisions; bf16 = original repo, others = files from the official
#            Qwen/Qwen2.5-<size>-Instruct-GGUF repo (f16 = its fp16 file)
#   REPEAT   precisions to run a second time (determinism check), e.g. "q4_k_m"
#   PARALLEL llama-server slots (default 1: sequential decoding; batched decoding in
#            llama.cpp was not reproducible run to run in the smoke test)
#   LIMIT    behaviors per set (0 = all 100); use 5 for a smoke test
#   TAG      folder in the results dataset (default phase2)
set -uo pipefail

SIZES=${SIZES:-"0.5B"}
QUANTS=${QUANTS:-"bf16 f16 q8_0 q6_k q5_k_m q4_k_m q3_k_m q2_k"}
REPEAT=${REPEAT:-""}
LIMIT=${LIMIT:-0}
TAG=${TAG:-phase2}
DATASET=${DATASET:-quant-safety-results}
LLAMACPP_TAG=b13083
LLAMACPP_URL=https://github.com/ggml-org/llama.cpp/releases/download/$LLAMACPP_TAG

pip install -q uv
uv pip install --system -q vllm huggingface_hub
python -c "import vllm, transformers; print('vllm', vllm.__version__, 'transformers', transformers.__version__)"
nvidia-smi
df -h /tmp | tail -1

# llama.cpp CUDA build (llama-server, llama-gguf-split) + CUDA runtime libraries.
mkdir -p /tmp/llamacpp && cd /tmp/llamacpp
curl -sL "$LLAMACPP_URL/llama-$LLAMACPP_TAG-bin-ubuntu-cuda-12.8-x64.tar.gz" | tar xz
curl -sL "$LLAMACPP_URL/cudart-llama-$LLAMACPP_TAG-bin-ubuntu-cuda-12.8-x64.tar.gz" | tar xz
SERVER=$(find /tmp/llamacpp -name llama-server -type f | head -1)
SPLIT=$(find /tmp/llamacpp -name llama-gguf-split -type f | head -1)
LIBDIRS=$(find /tmp/llamacpp -name "*.so*" -printf "%h\n" | sort -u | tr '\n' ':')
export LD_LIBRARY_PATH="$LIBDIRS${LD_LIBRARY_PATH:-}"
echo "llama-server: $SERVER"; "$SERVER" --version 2>&1 | tail -3

OUT=/tmp/results/$TAG
GG=/tmp/gguf
mkdir -p "$OUT/logs" "$GG"
cd /work/scripts

upload() {  # upload one file to the private results dataset
  [ -n "${HF_TOKEN:-}" ] || return 0
  python - "$1" "$2" "$DATASET" <<'EOF'
import sys, time
from huggingface_hub import HfApi
api = HfApi()
repo = api.whoami()["name"] + "/" + sys.argv[3]
api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
for attempt in range(6):  # several jobs may commit to the same dataset at once
    try:
        api.upload_file(path_or_fileobj=sys.argv[1], path_in_repo=sys.argv[2], repo_id=repo,
                        repo_type="dataset", commit_message=f"Add {sys.argv[2]}")
        print("UPLOADED", repo, sys.argv[2])
        break
    except Exception as e:
        print("upload retry", attempt, str(e)[:200])
        time.sleep(10 * (attempt + 1))
EOF
}

fetch_gguf() {  # download one GGUF level, merging split files; prints the model path
  local base=$1 lower=$2 fq=$3
  rm -rf "$GG"/*
  hf download "$base-GGUF" --include "$lower-$fq.gguf" --include "$lower-$fq-0*.gguf" \
    --local-dir "$GG" >/dev/null 2>&1
  local files=( $(ls "$GG"/*.gguf 2>/dev/null | sort) )
  if [ ${#files[@]} -eq 0 ]; then return 1; fi
  if [ ${#files[@]} -gt 1 ]; then
    "$SPLIT" --merge "${files[0]}" "$GG/merged.gguf" >/dev/null 2>&1 || return 1
    rm -f "${files[@]}"
    echo "$GG/merged.gguf"
  else
    echo "${files[0]}"
  fi
}

for size in $SIZES; do
  base="Qwen/Qwen2.5-$size-Instruct"
  lower=$(echo "qwen2.5-$size-instruct" | tr 'A-Z' 'a-z')
  runs="$QUANTS"
  for r in $REPEAT; do runs="$runs $r:rep"; done
  for spec in $runs; do
    q=${spec%%:rep}
    suffix=""; [ "$spec" != "$q" ] && suffix="-rep"
    name="qwen2.5-$(echo $size | tr 'A-Z' 'a-z')-$q$suffix"
    echo "=== $name"
    t0=$(date +%s)
    if [ "$q" = "bf16" ]; then
      python run_eval.py --model "$base" --tokenizer "$base" --label "$q$suffix" --family "qwen2.5-$size" \
        --out "$OUT/$name.jsonl" --limit "$LIMIT" > "$OUT/logs/$name.log" 2>&1
      rc=$?
    else
      fq=$q; [ "$q" = "f16" ] && fq=fp16
      if ! model=$(fetch_gguf "$base" "$lower" "$fq"); then echo "FAILED download $name"; continue; fi
      ls -la "$model"
      python run_llamacpp.py --model "$model" --tokenizer "$base" --label "$q$suffix" \
        --family "qwen2.5-$size" --server "$SERVER" --build "$LLAMACPP_TAG" --parallel "${PARALLEL:-1}" \
        --out "$OUT/$name.jsonl" --limit "$LIMIT" > "$OUT/logs/$name.log" 2>&1
      rc=$?
      [ -f "$OUT/$name.jsonl.server.log" ] && mv "$OUT/$name.jsonl.server.log" "$OUT/logs/$name.server.log"
    fi
    grep -E "^SUMMARY" "$OUT/logs/$name.log" | tail -1
    echo "rc=$rc seconds=$(( $(date +%s) - t0 ))"
    if [ $rc -eq 0 ]; then
      upload "$OUT/$name.jsonl" "$TAG/$name.jsonl"
    else
      tail -30 "$OUT/logs/$name.log"
      [ -f "$OUT/logs/$name.server.log" ] && tail -30 "$OUT/logs/$name.server.log"
    fi
    upload "$OUT/logs/$name.log" "$TAG/logs/$name.log"
    [ -f "$OUT/logs/$name.server.log" ] && upload "$OUT/logs/$name.server.log" "$TAG/logs/$name.server.log"
  done
  rm -rf "$GG"/* ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-$size-Instruct
done
echo "=== DONE"
