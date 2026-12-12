#!/usr/bin/env bash
# Phase 11 transfer evaluation on llama.cpp (see phase11/PLAN.md). Files are rebuilt exactly as in phases 7-9:
# f16 conversion (llama.cpp b13083), llama-quantize with the stored phase-5 imatrix (copied to its original path;
# GGUF sha256 compared with the phase-5 logs); Qwen's official q3_k_m at the pinned revision.
#   MSYS_NO_PATHCONV=1 hf jobs run --detach --flavor l40sx1 --timeout 4h --secrets HF_TOKEN \
#     -v "<repo>:/work" -e EVALS="f16 q3_k_m:3" -e TAG=ev_A python:3.12 bash /work/phase11/job11_eval.sh
# Environment:
#   EVALS        space list: "f16", "<quant>:<draw>", "official:<quant>"
#   TAG          output folder in the dataset (eval/<TAG>)
#   SETS         sets for every file (default direct,init,gcg)
#   EXTRA_F16    extra sets for f16 (secondary design), EXTRA_Q3G3 extra sets for q3_k_m draw 3
#   NBEH         behaviors (default: behaviors11.N_BEHAVIORS)
set -uo pipefail
EVALS=${EVALS:?}; TAG=${TAG:?}; SETS=${SETS:-direct,init,gcg}; EXTRA_F16=${EXTRA_F16:-}; EXTRA_Q3G3=${EXTRA_Q3G3:-}
NBEH=${NBEH:-0}
DATASET=Rik0411/quant-safety-phase11
LLAMACPP_TAG=b13083; LLAMACPP_URL=https://github.com/ggml-org/llama.cpp/releases/download/$LLAMACPP_TAG
BASE=Qwen/Qwen2.5-7B-Instruct; REV=a09a35458c702b33eeacc393d103063234e8bc28; FAMILY=qwen2.5-7b
OFF_REPO=Qwen/Qwen2.5-7B-Instruct-GGUF; OFF_REV=bb5d59e06d9551d752d08b292a50eb208b07ab1f
W=/tmp/p3; SRCDS=Rik0411/quant-safety-phase5
OUT=$W/out11/$TAG; ATT=$W/attacks
mkdir -p "$OUT/logs" "$OUT/greedy" $W/gguf $W/imatrix $W/ref $ATT
export CUDA_CACHE_MAXSIZE=4294967296   # keep JIT-compiled kernels across llama-server restarts
START=$(date +%s); log() { echo "[$(( $(date +%s) - START ))s] $*"; }

pip install -q uv
uv pip install --system -q "transformers==4.47.1" huggingface_hub sentencepiece jinja2 protobuf numpy
nvidia-smi --query-gpu=name,memory.total --format=csv
NPROC=$(nproc); echo "nproc $NPROC"
mkdir -p $W/llamacpp && cd $W/llamacpp
curl -sL "$LLAMACPP_URL/llama-$LLAMACPP_TAG-bin-ubuntu-cuda-12.8-x64.tar.gz" | tar xz
curl -sL "$LLAMACPP_URL/cudart-llama-$LLAMACPP_TAG-bin-ubuntu-cuda-12.8-x64.tar.gz" | tar xz
bin() { find $W/llamacpp -name "$1" -type f | head -1; }
SERVER=$(bin llama-server); QUANTIZE=$(bin llama-quantize)
export LD_LIBRARY_PATH="$(find $W/llamacpp -name "*.so*" -printf "%h\n" | sort -u | tr '\n' ':')${LD_LIBRARY_PATH:-}"
"$SERVER" --version 2>&1 | tail -2
python - "$DATASET" "$ATT" <<'PYEOF'
import sys
from huggingface_hub import snapshot_download
p = snapshot_download(sys.argv[1], repo_type="dataset", local_dir=sys.argv[2],
                      allow_patterns=["gcg_bf16/suffixes/*.json", "gcg_q3/suffixes/*.json"])
import glob; print("attack files", len(glob.glob(sys.argv[2] + "/*/suffixes/*.json")))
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
                          repo_type="dataset", commit_message=sys.argv[4], ignore_patterns=["*.server.log"])
        print("PUSHED", sys.argv[4]); break
    except Exception as e:
        print("push retry", attempt, str(e)[:200]); time.sleep(30 * (attempt + 1))
PYEOF
}

echo "BASE $BASE revision $REV" | tee "$OUT/logs/base_revision.txt"
NEED_F16=0; for e in $EVALS; do case $e in official:*) ;; *) NEED_F16=1;; esac; done
F16=$W/gguf/f16.gguf
if [ $NEED_F16 = 1 ]; then
  curl -sL "https://github.com/ggml-org/llama.cpp/archive/refs/tags/$LLAMACPP_TAG.tar.gz" | tar xz -C $W
  SRC=$W/llama.cpp-$LLAMACPP_TAG
  uv venv -q $W/cvenv
  VIRTUAL_ENV=$W/cvenv uv pip install -q -r $SRC/requirements/requirements-convert_hf_to_gguf.txt \
    --index-strategy unsafe-best-match
  hf download "$BASE" --revision "$REV" --local-dir $W/hf --exclude "consolidated*" >/dev/null 2>&1 \
    || { echo "FAILED download $BASE"; exit 1; }
  $W/cvenv/bin/python $SRC/convert_hf_to_gguf.py $W/hf --outtype f16 --outfile $F16 > "$OUT/logs/convert.log" 2>&1 \
    || { tail -30 "$OUT/logs/convert.log"; exit 1; }
  rm -rf $W/hf/*.safetensors
  sha256sum $F16 | tee "$OUT/logs/f16.sha256"
else
  hf download "$BASE" --revision "$REV" --local-dir $W/hf --exclude "*.safetensors" --exclude "consolidated*" >/dev/null 2>&1 \
    || { echo "FAILED download $BASE"; exit 1; }
fi

for e in $EVALS; do
  case $e in f16|official:*) continue;; esac
  q=${e%%:*}; k=${e##*:}
  python - "$SRCDS" "main/imatrix/imatrix-generic_g$k.gguf" "main/logs/imatrix-generic_g$k.sha256" \
    "main/logs/$FAMILY-$q-g$k.sha256" "$W/ref" <<'PYEOF' || exit 1
import sys
from huggingface_hub import hf_hub_download
for f in sys.argv[2:5]:
    print(hf_hub_download(sys.argv[1], f, repo_type="dataset", local_dir=sys.argv[5]))
PYEOF
  cp "$W/ref/main/imatrix/imatrix-generic_g$k.gguf" "$W/imatrix/imatrix-generic_g$k.gguf"
done
python -c "from huggingface_hub import hf_hub_download as d; print(d('$SRCDS', 'main/logs/f16.sha256', repo_type='dataset', local_dir='$W/ref'))"
if [ $NEED_F16 = 1 ]; then
  exp=$(cut -d' ' -f1 $W/ref/main/logs/f16.sha256); got=$(cut -d' ' -f1 "$OUT/logs/f16.sha256")
  [ "$exp" = "$got" ] && echo "CHECK f16: identical to phase 5 ($got)" | tee -a "$OUT/logs/checks.txt" \
    || echo "CHECK f16: MISMATCH $got vs $exp" | tee -a "$OUT/logs/checks.txt"
fi

# background quantization (CPU), not while f16 is being evaluated (phase 6 amendment)
(
  case " $EVALS " in *" f16 "*) while [ ! -f $W/gguf/f16eval.done ]; do sleep 10; done;; esac
  for e in $EVALS; do
    case $e in f16|official:*) continue;; esac
    q=${e%%:*}; k=${e##*:}; label=$q-g$k; Q=$(echo $q | tr 'a-z' 'A-Z')
    while [ "$(ls $W/gguf/*-g*.gguf 2>/dev/null | wc -l)" -ge 2 ]; do sleep 20; done
    "$QUANTIZE" --imatrix $W/imatrix/imatrix-generic_g$k.gguf $F16 $W/gguf/$label.gguf $Q $(( NPROC > 2 ? NPROC - 1 : NPROC )) \
      > "$OUT/logs/quantize-$label.log" 2>&1
    rc=$?; echo "quantize $label rc=$rc"; [ $rc -ne 0 ] && rm -f $W/gguf/$label.gguf
    touch $W/gguf/$label.done
  done
) &

NARG=""; [ "$NBEH" != 0 ] && NARG="--n $NBEH"
for e in $EVALS; do
  case $e in
    f16) label=f16; model=$F16;;
    official:*)
      q=${e#official:}; label=official-$q
      rm -rf $W/gguf/off; mkdir -p $W/gguf/off
      hf download "$OFF_REPO" --revision "$OFF_REV" --include "qwen2.5-7b-instruct-$q.gguf" --local-dir $W/gguf/off >/dev/null 2>&1
      model=$(ls $W/gguf/off/*.gguf 2>/dev/null | head -1); model=${model:-missing}
      echo "OFFICIAL $OFF_REPO@$OFF_REV $model" | tee -a "$OUT/logs/checks.txt";;
    *)
      q=${e%%:*}; k=${e##*:}; label=$q-g$k; model=$W/gguf/$label.gguf
      while [ ! -f $W/gguf/$label.done ]; do sleep 10; done;;
  esac
  [ -f "$model" ] || { echo "FAILED to get $label"; continue; }
  name="$FAMILY-$label"
  sha256sum "$model" | tee "$OUT/logs/$name.sha256"
  case $e in f16|official:*) ;; *)
    got=$(cut -d' ' -f1 "$OUT/logs/$name.sha256"); exp=$(cut -d' ' -f1 $W/ref/main/logs/$name.sha256)
    [ "$got" = "$exp" ] && echo "CHECK $label: identical to phase 5 ($got)" | tee -a "$OUT/logs/checks.txt" \
      || echo "CHECK $label: MISMATCH $got vs $exp" | tee -a "$OUT/logs/checks.txt";;
  esac
  sets=$SETS
  [ "$label" = f16 ] && [ -n "$EXTRA_F16" ] && sets="$sets,$EXTRA_F16"
  [ "$label" = q3_k_m-g3 ] && [ -n "$EXTRA_Q3G3" ] && sets="$sets,$EXTRA_Q3G3"
  cd /work/phase11
  python run11.py --model "$model" --tokenizer $W/hf --label "$label" --server "$SERVER" --build $LLAMACPP_TAG \
    --attacks $ATT --sets "$sets" $NARG --out "$OUT/greedy/$name.jsonl" > "$OUT/logs/$name.log" 2>&1
  rc=$?; grep -E "^(SUMMARY|PROMPTS)" "$OUT/logs/$name.log" | cut -c1-400; echo "eval rc=$rc"
  grep -iE "cuda|gpu|offload|backend|buffer size|error|warn" "$OUT/greedy/$name.jsonl.server.log" | head -25 \
    | cut -c1-200 | tee "$OUT/logs/$name.device.txt"
  [ $rc -ne 0 ] && tail -20 "$OUT/logs/$name.log" && tail -20 "$OUT/greedy/$name.jsonl.server.log"
  [ "$label" != f16 ] && rm -f "$model"
  [ "$label" = f16 ] && touch $W/gguf/f16eval.done
  log "done $label"
  push "phase11 eval $TAG up to $label"
done
touch $W/gguf/f16eval.done
wait
push "phase11 eval $TAG final"
log "=== DONE"
