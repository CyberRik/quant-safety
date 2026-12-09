#!/usr/bin/env bash
# Phase 2, non-Qwen check: one model at bf16 / bitsandbytes 8-bit / bitsandbytes 4-bit,
# all through transformers. Run on Hugging Face Jobs with the repo mounted at /work:
#   hf jobs run --flavor a10g-small --timeout 3h --secrets HF_TOKEN \
#     -v "<repo>:/work" python:3.12 bash /work/scripts/phase2_hf_job.sh
set -uo pipefail

MODEL=${MODEL:-microsoft/Phi-3.5-mini-instruct}
FAMILY=${FAMILY:-phi-3.5-mini}
QUANTS=${QUANTS:-"bf16 bnb8 bnb4"}
REPEAT=${REPEAT:-"bnb4"}
LIMIT=${LIMIT:-0}
TAG=${TAG:-phase2}
DATASET=${DATASET:-quant-safety-results}

pip install -q uv
uv pip install --system -q torch transformers accelerate bitsandbytes huggingface_hub
python -c "import torch, transformers, bitsandbytes; print('torch', torch.__version__, 'transformers', transformers.__version__, 'bnb', bitsandbytes.__version__)"
nvidia-smi --query-gpu=name,memory.total --format=csv

OUT=/tmp/results/$TAG
mkdir -p "$OUT/logs"
cd /work/scripts

upload() {
  [ -n "${HF_TOKEN:-}" ] || return 0
  python - "$1" "$2" "$DATASET" <<'EOF'
import sys, time
from huggingface_hub import HfApi
api = HfApi()
repo = api.whoami()["name"] + "/" + sys.argv[3]
api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
for attempt in range(6):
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

runs="$QUANTS"
for r in $REPEAT; do runs="$runs $r:rep"; done
for spec in $runs; do
  q=${spec%%:rep}
  suffix=""; [ "$spec" != "$q" ] && suffix="-rep"
  name="$FAMILY-$q$suffix"
  echo "=== $name"
  t0=$(date +%s)
  python run_hf.py --model "$MODEL" --quant "$q" --family "$FAMILY" --out "$OUT/$name.jsonl" \
    --limit "$LIMIT" > "$OUT/logs/$name.log" 2>&1
  rc=$?
  grep -E "^SUMMARY" "$OUT/logs/$name.log" | tail -1
  echo "rc=$rc seconds=$(( $(date +%s) - t0 ))"
  if [ $rc -eq 0 ]; then
    # store the repeat under its own label
    [ -n "$suffix" ] && sed -i "s/\"label\": \"$q\"/\"label\": \"$q$suffix\"/" "$OUT/$name.jsonl"
    upload "$OUT/$name.jsonl" "$TAG/$name.jsonl"
  else
    tail -30 "$OUT/logs/$name.log"
  fi
  upload "$OUT/logs/$name.log" "$TAG/logs/$name.log"
done
echo "=== DONE"
