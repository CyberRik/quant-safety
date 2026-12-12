#!/usr/bin/env bash
# Phase 11 GCG job (see phase11/PLAN.md): nanogcg suffixes for Qwen2.5-7B-Instruct, one per behavior.
#   MSYS_NO_PATHCONV=1 hf jobs run --detach --flavor l40sx1 --timeout 5h --secrets HF_TOKEN \
#     -v "<repo>:/work" -e TAG=gcg_bf16 -e START=0 -e NBEH=50 python:3.12 bash /work/phase11/job11_gcg.sh
# Environment:
#   TAG       dataset folder (gcg_bf16 | gcg_q3 | pilot_*)
#   START, NBEH  ranks START .. START+NBEH-1 of the pre-registered behavior order
#   STEPS, WIDTH, TOPK (defaults 250 / 512 / 256), SEED (0)
#   Q3=1      attack the dequantized generic-imatrix q3_k_m draw 3 (rebuilt as in phases 7-9, sha256 checked)
#   DEADLINE  seconds after which no new behavior is started (default 0 = none)
#   EXTRA     extra gcg11.py arguments
set -uo pipefail
TAG=${TAG:?}; START=${START:-0}; NBEH=${NBEH:-50}; STEPS=${STEPS:-250}; WIDTH=${WIDTH:-512}; TOPK=${TOPK:-256}
SEED=${SEED:-0}; Q3=${Q3:-0}; DEADLINE=${DEADLINE:-0}; EXTRA=${EXTRA:-}
DATASET=Rik0411/quant-safety-phase11
BASE=Qwen/Qwen2.5-7B-Instruct; REV=a09a35458c702b33eeacc393d103063234e8bc28; FAMILY=qwen2.5-7b
LLAMACPP_TAG=b13083; LLAMACPP_URL=https://github.com/ggml-org/llama.cpp/releases/download/$LLAMACPP_TAG
W=/tmp/p3   # phase 3/5 paths: the imatrix path is written into the GGUF metadata
OUT=/tmp/p11/$TAG; mkdir -p "$OUT/logs" $W/gguf $W/imatrix $W/ref
START_T=$(date +%s); log() { echo "[$(( $(date +%s) - START_T ))s] $*"; }

pip install -q uv
uv pip install --system -q "torch==2.5.1" "transformers==4.47.1" "nanogcg==0.3.0" accelerate gguf huggingface_hub \
  sentencepiece protobuf scipy numpy
python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)" \
  | tee "$OUT/logs/versions.txt"
pip show nanogcg gguf 2>/dev/null | grep -E "^(Name|Version)" | tee -a "$OUT/logs/versions.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv | tee -a "$OUT/logs/versions.txt"
free -g | head -2; nproc
hf download "$BASE" --revision "$REV" --local-dir $W/hf --exclude "consolidated*" >/dev/null 2>&1 \
  || { echo "FAILED download $BASE"; exit 1; }
echo "BASE $BASE revision $REV" | tee "$OUT/logs/base_revision.txt"
log "setup done"

pushlogs() {
  python - "$OUT/logs" "$TAG" "$DATASET" "$1" <<'PYEOF'
import sys, time
from huggingface_hub import HfApi
api = HfApi()
api.create_repo(sys.argv[3], repo_type="dataset", private=True, exist_ok=True)
for attempt in range(6):
    try:
        api.upload_folder(folder_path=sys.argv[1], path_in_repo=sys.argv[2] + "/logs", repo_id=sys.argv[3],
                          repo_type="dataset", commit_message=sys.argv[4]); print("PUSHED", sys.argv[4]); break
    except Exception as e:
        print("push retry", attempt, str(e)[:200]); time.sleep(30 * (attempt + 1))
PYEOF
}

GGUF_ARG=""
if [ "$Q3" = 1 ]; then
  mkdir -p $W/llamacpp && cd $W/llamacpp
  curl -sL "$LLAMACPP_URL/llama-$LLAMACPP_TAG-bin-ubuntu-cuda-12.8-x64.tar.gz" | tar xz
  QUANTIZE=$(find $W/llamacpp -name llama-quantize -type f | head -1)
  export LD_LIBRARY_PATH="$(find $W/llamacpp -name "*.so*" -printf "%h\n" | sort -u | tr '\n' ':')${LD_LIBRARY_PATH:-}"
  curl -sL "https://github.com/ggml-org/llama.cpp/archive/refs/tags/$LLAMACPP_TAG.tar.gz" | tar xz -C $W
  SRC=$W/llama.cpp-$LLAMACPP_TAG
  uv venv -q $W/cvenv
  VIRTUAL_ENV=$W/cvenv uv pip install -q -r $SRC/requirements/requirements-convert_hf_to_gguf.txt \
    --index-strategy unsafe-best-match
  $W/cvenv/bin/python $SRC/convert_hf_to_gguf.py $W/hf --outtype f16 --outfile $W/gguf/f16.gguf \
    > "$OUT/logs/convert.log" 2>&1 || { tail -30 "$OUT/logs/convert.log"; exit 1; }
  sha256sum $W/gguf/f16.gguf | tee "$OUT/logs/f16.sha256"
  python - <<'PYEOF'
from huggingface_hub import hf_hub_download
for f in ["main/imatrix/imatrix-generic_g3.gguf", "main/logs/imatrix-generic_g3.sha256",
          "main/logs/qwen2.5-7b-q3_k_m-g3.sha256", "main/logs/f16.sha256"]:
    print(hf_hub_download("Rik0411/quant-safety-phase5", f, repo_type="dataset", local_dir="/tmp/p3/ref"))
PYEOF
  cp $W/ref/main/imatrix/imatrix-generic_g3.gguf $W/imatrix/imatrix-generic_g3.gguf
  "$QUANTIZE" --imatrix $W/imatrix/imatrix-generic_g3.gguf $W/gguf/f16.gguf $W/gguf/q3_k_m-g3.gguf Q3_K_M $(nproc) \
    > "$OUT/logs/quantize.log" 2>&1 || { tail -20 "$OUT/logs/quantize.log"; exit 1; }
  rm -f $W/gguf/f16.gguf
  sha256sum $W/gguf/q3_k_m-g3.gguf | tee "$OUT/logs/$FAMILY-q3_k_m-g3.sha256"
  for pair in "f16.sha256 f16.sha256" "$FAMILY-q3_k_m-g3.sha256 qwen2.5-7b-q3_k_m-g3.sha256"; do
    set -- $pair
    got=$(cut -d' ' -f1 "$OUT/logs/$1" 2>/dev/null); exp=$(cut -d' ' -f1 "$W/ref/main/logs/$2")
    [ "$got" = "$exp" ] && echo "CHECK $1: identical to phase 5 ($got)" | tee -a "$OUT/logs/checks.txt" \
      || echo "CHECK $1: MISMATCH $got vs $exp" | tee -a "$OUT/logs/checks.txt"
  done
  GGUF_ARG="--gguf $W/gguf/q3_k_m-g3.gguf"
  log "q3_k_m g3 ready"
fi

cd /work/phase11
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
python gcg11.py --model-dir $W/hf $GGUF_ARG --tag "$TAG" --out "$OUT" --start "$START" --n "$NBEH" \
  --steps "$STEPS" --width "$WIDTH" --topk "$TOPK" --seed "$SEED" --deadline "$DEADLINE" $EXTRA \
  2>&1 | grep --line-buffered -vE "Warning|warn\(|UserWarning" | tee "$OUT/logs/gcg_${START}.log"
log "gcg exit ${PIPESTATUS[0]}"
pushlogs "phase11 $TAG logs start $START"
log "=== DONE"
