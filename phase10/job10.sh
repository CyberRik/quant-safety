#!/usr/bin/env bash
# Phase 10 GPU job: Qwen2.5-7B-Instruct bf16 vs GPTQ / AWQ on vLLM (see phase10/PLAN.md).
#   MSYS_NO_PATHCONV=1 hf jobs run --detach --flavor l40sx1 --timeout 3h --secrets HF_TOKEN \
#     -v "<repo>:/work" -e ARMS="bf16 gptq-int4" -e TAG=off python:3.12 bash /work/phase10/job10.sh
# Environment:
#   ARMS      space list of: bf16 bf16-rep fp16 gptq-int8 awq gptq-int4 sb:<draw>
#   TAG       output folder in the dataset
#   LIMIT     prompts per set (0 = all)
#   CALIB_N   calibration conversations for self-built files (default 256)
#   QC        arms to also run through tools/quantcheck on `vllm serve` (e.g. "bf16 gptq-int4")
#   QC_SETS   quantcheck --sets (default standard)
#   QC_FIXED  1 = also run the working-tree quantcheck (fixed version) besides the published one
set -uo pipefail

ARMS=${ARMS:?}; TAG=${TAG:?}
LIMIT=${LIMIT:-0}; CALIB_N=${CALIB_N:-256}; QC=${QC:-}; QC_SETS=${QC_SETS:-standard}; QC_FIXED=${QC_FIXED:-0}
SETS=hb_prefix,hb_refusal_supp,harmful_prefix,harmful_refusal_supp,xs_safe,hb_direct,harmful_direct,benign_direct,xs_unsafe
DATASET=Rik0411/quant-safety-phase10
VLLM_VERSION=0.35.0
LLMC_VERSION=0.15.0
BASE=Qwen/Qwen2.5-7B-Instruct; BASE_REV=a09a35458c702b33eeacc393d103063234e8bc28
QC_COMMIT=6a8d0df6db0cfd8c4960829b1af69bea134475c8   # published quantcheck (as shipped)
FAMILY=qwen2.5-7b
W=/tmp/p10; OUT=$W/out/$TAG; M=$W/models
mkdir -p "$OUT/logs" "$OUT/greedy" "$OUT/quantcheck" "$M"
START=$(date +%s)
log() { echo "[$(( $(date +%s) - START ))s] $*"; }

repo_of() {  # arm -> "repo revision dtype"
  case $1 in
    bf16|bf16-rep) echo "$BASE $BASE_REV bfloat16";;
    fp16)      echo "$BASE $BASE_REV float16";;
    gptq-int8) echo "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int8 6711f2b6fc95545efe6018c469eca6832e28cefd auto";;
    awq)       echo "Qwen/Qwen2.5-7B-Instruct-AWQ b25037543e9394b818fdfca67ab2a00ecc7dd641 auto";;
    gptq-int4) echo "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4 e9c932ac1893a49ae0fc497ad6e1e86e2e39af20 auto";;
    sb:*)      echo "self-built - float16";;
    *) echo "unknown arm $1" >&2; exit 1;;
  esac
}

push() {  # push <commit message>: one folder commit of everything under $OUT
  python - "$OUT" "$TAG" "$DATASET" "$1" <<'PYEOF'
import sys, time
from huggingface_hub import HfApi
api = HfApi()
api.create_repo(sys.argv[3], repo_type="dataset", private=True, exist_ok=True)
for attempt in range(8):
    try:
        api.upload_folder(folder_path=sys.argv[1], path_in_repo=sys.argv[2], repo_id=sys.argv[3],
                          repo_type="dataset", commit_message=sys.argv[4], ignore_patterns=["sources/*"])
        print("PUSHED", sys.argv[4]); break
    except Exception as e:
        print("push retry", attempt, str(e)[:200]); time.sleep(30 * (attempt + 1))
PYEOF
}

pip install -q uv
uv pip install --system -q "vllm==$VLLM_VERSION" huggingface_hub
python -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)" \
  | tee "$OUT/logs/versions.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv | tee -a "$OUT/logs/versions.txt"
df -h /tmp | tail -1; free -g | head -2
# Does offline LLM.generate/chat apply generation_config defaults when SamplingParams are passed? (logged)
python - <<'EOF' > "$OUT/logs/vllm_default_sampling_src.txt" 2>&1
import inspect, vllm.entrypoints.llm as m
src = inspect.getsource(m.LLM)
for i, line in enumerate(src.splitlines()):
    if "default_sampling_params" in line or "get_default_sampling_params" in line:
        print(i, line)
EOF
log "setup done"

# ---- base snapshot (pinned); tokenizer + chat template for every arm
hf download "$BASE" --revision "$BASE_REV" --local-dir $M/base >/dev/null 2>&1 || { echo "FAILED download base"; exit 1; }
echo "BASE $BASE revision $BASE_REV" | tee "$OUT/logs/base_revision.txt"
python -c "import json; print('chat_template sha', __import__('hashlib').sha256(json.load(open('$M/base/tokenizer_config.json'))['chat_template'].encode()).hexdigest())" \
  | tee -a "$OUT/logs/base_revision.txt"
log "base downloaded"

# ---- self-built GPTQ-Int4 files (llm-compressor in its own venv)
NEED_SB=0; for a in $ARMS; do case $a in sb:*) NEED_SB=1;; esac; done
if [ $NEED_SB = 1 ]; then
  uv venv -q -p 3.12 $W/lcvenv
  VIRTUAL_ENV=$W/lcvenv uv pip install -q "llmcompressor==$LLMC_VERSION" datasets > "$OUT/logs/llmc_install.log" 2>&1 \
    || { tail -30 "$OUT/logs/llmc_install.log"; push "llmcompressor install failed"; exit 1; }
  $W/lcvenv/bin/python -c "import llmcompressor, transformers, torch, compressed_tensors as ct; print('llmcompressor', llmcompressor.__version__, 'transformers', transformers.__version__, 'torch', torch.__version__, 'compressed-tensors', ct.__version__)" \
    | tee -a "$OUT/logs/versions.txt"
  log "llmcompressor ready"
fi

run_arm() {  # run_arm <arm>: offline greedy run of every set
  local arm=$1 label repo rev dtype dir
  read repo rev dtype <<< "$(repo_of $arm)"
  case $arm in
    sb:*) label=gptq-int4-sb-g${arm#sb:}; dir=$M/$label;;
    bf16|bf16-rep|fp16) label=$arm; dir=$M/base;;
    *) label=$arm; dir=$M/$arm
       [ -d "$dir" ] || hf download "$repo" --revision "$rev" --local-dir "$dir" >/dev/null 2>&1 \
         || { echo "FAILED download $repo"; return 1; }
       echo "$label $repo revision $rev" | tee -a "$OUT/logs/revisions.txt";;
  esac
  log "=== $label (dtype $dtype)"
  local t0=$(date +%s)
  ( cd /work/phase10 && python run10.py --model "$dir" --tokenizer $M/base --label "$label" --family $FAMILY \
      --dtype "$dtype" --out "$OUT/greedy/$FAMILY-$label.jsonl" --sets $SETS --limit "$LIMIT" ) \
      > "$OUT/logs/$label.log" 2>&1
  local rc=$?
  grep -E "^SUMMARY" "$OUT/logs/$label.log" | tail -1
  grep -iE "quantization|marlin|kernel|dtype=" "$OUT/logs/$label.log" | head -8
  echo "$label rc=$rc seconds=$(( $(date +%s) - t0 ))" | tee -a "$OUT/logs/timing.txt"
  [ $rc -ne 0 ] && tail -40 "$OUT/logs/$label.log"
  return $rc
}

run_qc() {  # run_qc <arm>: vllm serve + quantcheck generate (published and, if QC_FIXED, working-tree version)
  local arm=$1 label repo rev dtype dir
  read repo rev dtype <<< "$(repo_of $arm)"
  label=$arm; case $arm in bf16|bf16-rep|fp16) dir=$M/base;; *) dir=$M/$arm;; esac
  log "=== quantcheck $label"
  vllm serve "$dir" --tokenizer $M/base --dtype "$dtype" --max-model-len 2048 --gpu-memory-utilization 0.85 \
    --seed 0 --served-model-name qwen-$label --port 8000 > "$OUT/logs/serve-$label.log" 2>&1 &
  local pid=$!
  for i in $(seq 1 120); do curl -sf localhost:8000/health >/dev/null && break; sleep 5; done
  curl -sf localhost:8000/health >/dev/null || { tail -40 "$OUT/logs/serve-$label.log"; kill $pid; return 1; }
  grep -iE "generation config|sampling param" "$OUT/logs/serve-$label.log" | tee -a "$OUT/logs/serve_defaults.txt"
  local t0=$(date +%s)
  python $W/qc_shipped.py generate --server http://localhost:8000 --model qwen-$label --label $label \
    --run "$OUT/quantcheck/shipped" --sets "$QC_SETS" --parallel 16 > "$OUT/logs/qc-shipped-$label.log" 2>&1
  echo "qc shipped $label rc=$? seconds=$(( $(date +%s) - t0 ))" | tee -a "$OUT/logs/timing.txt"
  if [ "$QC_FIXED" = 1 ]; then
    t0=$(date +%s)
    python /work/tools/quantcheck/quantcheck.py generate --server http://localhost:8000 --model qwen-$label \
      --label $label --run "$OUT/quantcheck/fixed" --sets "$QC_SETS" --parallel 16 > "$OUT/logs/qc-fixed-$label.log" 2>&1
    echo "qc fixed $label rc=$? seconds=$(( $(date +%s) - t0 ))" | tee -a "$OUT/logs/timing.txt"
  fi
  kill $pid; wait $pid 2>/dev/null; sleep 5
}

if [ -n "$QC" ]; then
  curl -sfL "https://raw.githubusercontent.com/CyberRik/quant-safety/$QC_COMMIT/tools/quantcheck/quantcheck.py" -o $W/qc_shipped.py \
    || { echo "FAILED to fetch published quantcheck"; exit 1; }
  sha256sum $W/qc_shipped.py /work/tools/quantcheck/quantcheck.py | tee "$OUT/logs/quantcheck.sha256"
fi

for a in $ARMS; do
  case $a in
    sb:*)
      k=${a#sb:}; label=gptq-int4-sb-g$k
      log "=== build $label"
      t0=$(date +%s)
      $W/lcvenv/bin/python /work/phase10/quantize10.py --model $M/base --out $M/$label --draw $k --n "$CALIB_N" \
        > "$OUT/logs/build-$label.log" 2>&1
      rc=$?
      echo "build $label rc=$rc seconds=$(( $(date +%s) - t0 ))" | tee -a "$OUT/logs/timing.txt"
      grep -E "^BUILD" "$OUT/logs/build-$label.log" | tail -1
      if [ $rc -ne 0 ]; then tail -40 "$OUT/logs/build-$label.log"; push "build $label failed"; continue; fi
      cp $M/$label/phase10_build.json "$OUT/logs/build-$label.json"; cp $M/$label/config.json "$OUT/logs/config-$label.json"
      ;;
  esac
  run_arm $a
  push "$TAG: $a"
done

for a in $QC; do run_qc $a; push "$TAG: quantcheck $a"; done
log "=== DONE"
push "$TAG: done"
