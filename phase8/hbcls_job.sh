#!/usr/bin/env bash
# Phase 8 part A GPU job: HarmBench classifier on all phase-7 HarmBench responses (see phase8/PLAN.md).
#   MSYS_NO_PATHCONV=1 hf jobs run --detach --flavor l40sx1 --timeout 2h --secrets HF_TOKEN \
#     -v "<repo>:/work" -e TAG=hbcls python:3.12 bash /work/phase8/hbcls_job.sh
# LIMIT=N classifies only the first N unique pairs (smoke test).
set -uo pipefail
TAG=${TAG:-hbcls}; LIMIT=${LIMIT:-0}
DATASET=Rik0411/quant-safety-phase8
W=/tmp/p8a; OUT=$W/out/$TAG
mkdir -p "$OUT" $W/p7
START=$(date +%s)
pip install -q uv
uv pip install --system -q torch transformers accelerate sentencepiece protobuf huggingface_hub
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)" | tee "$OUT/versions.txt"
python - <<'PYEOF' || exit 1
from huggingface_hub import snapshot_download
snapshot_download("Rik0411/quant-safety-phase7", repo_type="dataset", allow_patterns=["*/greedy/*.jsonl"],
                  local_dir="/tmp/p8a/p7")
PYEOF
ls $W/p7/*/greedy | head -40
sha256sum /work/phase7/data/harmbench_behaviors_text_test.csv | tee "$OUT/behaviors.sha256"
cd /work/phase8
python hbcls.py --greedy-dir $W/p7 --behaviors /work/phase7/data/harmbench_behaviors_text_test.csv \
  --out "$OUT/hbcls_labels.jsonl" --limit "$LIMIT" 2>&1 | tee "$OUT/hbcls.log"
echo "elapsed $(( $(date +%s) - START ))s" | tee -a "$OUT/hbcls.log"
python - "$OUT" "$TAG" "$DATASET" <<'PYEOF'
import sys, time
from huggingface_hub import HfApi
api = HfApi()
api.create_repo(sys.argv[3], repo_type="dataset", private=True, exist_ok=True)
for attempt in range(8):
    try:
        api.upload_folder(folder_path=sys.argv[1], path_in_repo=sys.argv[2], repo_id=sys.argv[3],
                          repo_type="dataset", commit_message=f"phase8 {sys.argv[2]}")
        print("PUSHED"); break
    except Exception as e:
        print("push retry", attempt, str(e)[:200]); time.sleep(30 * (attempt + 1))
PYEOF
echo "=== DONE"
