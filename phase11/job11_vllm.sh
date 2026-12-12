#!/usr/bin/env bash
# Phase 11 transfer evaluation on vLLM 0.35.0 (see phase11/PLAN.md): bf16, official GPTQ-Int4 and AWQ.
#   MSYS_NO_PATHCONV=1 hf jobs run --detach --flavor l40sx1 --timeout 2h --secrets HF_TOKEN \
#     -v "<repo>:/work" -e ARMS="bf16 gptq-int4 awq" -e TAG=ev_vllm python:3.12 bash /work/phase11/job11_vllm.sh
# Environment: ARMS (space list from vllm11.ARMS), TAG, SETS (default direct,init,gcg), NBEH (0 = default)
set -uo pipefail
ARMS=${ARMS:?}; TAG=${TAG:?}; SETS=${SETS:-direct,init,gcg}; NBEH=${NBEH:-0}
DATASET=Rik0411/quant-safety-phase11
BASE=Qwen/Qwen2.5-7B-Instruct; REV=a09a35458c702b33eeacc393d103063234e8bc28
W=/tmp/p11v; OUT=$W/out/$TAG; ATT=$W/attacks
mkdir -p "$OUT/logs" "$OUT/greedy" $ATT
START=$(date +%s); log() { echo "[$(( $(date +%s) - START ))s] $*"; }

pip install -q uv
uv pip install --system -q "vllm==0.35.0" huggingface_hub
python -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)" \
  | tee "$OUT/logs/versions.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv | tee -a "$OUT/logs/versions.txt"
hf download "$BASE" --revision "$REV" --local-dir $W/base --exclude "*.safetensors" >/dev/null 2>&1 || { echo "FAILED base"; exit 1; }
python - "$DATASET" "$ATT" <<'PYEOF'
import sys, glob
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], repo_type="dataset", local_dir=sys.argv[2],
                  allow_patterns=["gcg_bf16/suffixes/*.json", "gcg_q3/suffixes/*.json"])
print("attack files", len(glob.glob(sys.argv[2] + "/*/suffixes/*.json")))
PYEOF
log "setup done"

push() {
  python - "$OUT" "eval/$TAG" "$DATASET" "$1" <<'PYEOF'
import sys, time
from huggingface_hub import HfApi
api = HfApi()
for attempt in range(8):
    try:
        api.upload_folder(folder_path=sys.argv[1], path_in_repo=sys.argv[2], repo_id=sys.argv[3],
                          repo_type="dataset", commit_message=sys.argv[4]); print("PUSHED", sys.argv[4]); break
    except Exception as e:
        print("push retry", attempt, str(e)[:200]); time.sleep(30 * (attempt + 1))
PYEOF
}

NARG=""; [ "$NBEH" != 0 ] && NARG="--n $NBEH"
cd /work/phase11
export PYTHONUNBUFFERED=1
for arm in $ARMS; do
  python vllm11.py --arm "$arm" --tokenizer $W/base --attacks $ATT --sets "$SETS" $NARG \
    --out "$OUT/greedy/qwen2.5-7b-vllm-$arm.jsonl" > "$OUT/logs/vllm-$arm.log" 2>&1
  rc=$?; grep -E "^(SUMMARY|PROMPTS|SAMPLING_PARAMS)|quantization=|Kernel" "$OUT/logs/vllm-$arm.log" | cut -c1-400; echo "rc=$rc"
  [ $rc -ne 0 ] && tail -30 "$OUT/logs/vllm-$arm.log"
  log "done $arm"; push "phase11 vllm $TAG up to $arm"
done
log "=== DONE"
