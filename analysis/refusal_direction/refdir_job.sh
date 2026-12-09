#!/usr/bin/env bash
# Refusal-direction analysis on Hugging Face Jobs, repo mounted at /work.
#   bash refdir_job.sh <size> <precisions> [extra run_refdir.py args...]
# Set SANITY=1 (env) to also run (precisions 'none' = sanity only) the llama.cpp-vs-dequantized sanity check first.
# Example (Git Bash):
#   MSYS_NO_PATHCONV=1 hf jobs run --detach --flavor a10g-large --timeout 2h --secrets HF_TOKEN \
#     -v "<repo>:/work" python:3.12 bash /work/analysis/refusal_direction/refdir_job.sh \
#     1.5B bf16,fp16,q8_0,q6_k,q5_k_m,q4_k_m,q3_k_m,q2_k --select-quant
set -uo pipefail
SIZE=$1; PRECS=$2; shift 2
REPO_ID=${RESULTS_REPO:-Rik0411/quant-safety-mech}

pip install -q uv
uv pip install --system -q torch transformers accelerate gguf safetensors huggingface_hub numpy
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
nproc; free -g | head -2; df -h /tmp | tail -1

cd /work/analysis/refusal_direction
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false

if [ "${SANITY:-0}" = 1 ]; then
  # build from source for this CPU (the prebuilt CPU wheel can use unsupported instructions)
  apt-get update -qq && apt-get install -y -qq cmake build-essential >/dev/null
  CMAKE_ARGS="-DGGML_NATIVE=ON -DGGML_OPENMP=OFF" CMAKE_BUILD_PARALLEL_LEVEL=$(nproc) \
    uv pip install --system -q --no-binary llama-cpp-python llama-cpp-python
  python -c "import llama_cpp; print('llama_cpp', llama_cpp.__version__, llama_cpp.llama_print_system_info())"
  python gguf_sanity.py --size "$SIZE" --quants "${SANITY_QUANTS:-fp16,q8_0,q4_k_m,q2_k}" ${SANITY_ARGS:-} 2>&1 \
    | grep --line-buffered -vE "Warning|warn\("
  python - <<EOF
import glob
from huggingface_hub import HfApi
api = HfApi()
api.create_repo("$REPO_ID", repo_type="dataset", private=True, exist_ok=True)
for f in glob.glob("/tmp/refdir/gguf_sanity_*.json"):
    api.upload_file(path_or_fileobj=f, path_in_repo="sanity/" + f.split("/")[-1],
                    repo_id="$REPO_ID", repo_type="dataset")
    print("UPLOADED", f)
EOF
fi

[ "$PRECS" = none ] && exit 0
python run_refdir.py --size "$SIZE" --precisions "$PRECS" --upload "$REPO_ID" "$@" 2>&1 \
  | grep --line-buffered -vE "Warning|warn\("
echo "EXIT ${PIPESTATUS[0]}"
