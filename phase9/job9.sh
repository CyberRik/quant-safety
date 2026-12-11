#!/usr/bin/env bash
# Phase 9 GPU job: k sampled responses per prompt for the key phase 5-8 files (see phase9/PLAN.md).
# Files are rebuilt exactly as in phases 7-8: f16 conversion (llama.cpp b13083), llama-quantize with the stored
# phase-5/6/8 imatrix (copied to its original path; GGUF sha256 compared with the earlier logs). Generation:
# phase9/run9.py (llama-server NP slots, HF chat-template ids, model's own sampling defaults, 256 tokens).
#   MSYS_NO_PATHCONV=1 hf jobs run --detach --flavor l40sx1 --timeout 6h --secrets HF_TOKEN \
#     -v "<repo>:/work" -e MODEL=qwen7 -e EVALS="f16 q3_k_m:3" -e TAG=q7_A python:3.12 bash /work/phase9/job9.sh
# Environment:
#   MODEL   qwen7 | qwen14 | olmo
#   EVALS   space list: "f16", "<quant>:<draw>", "official:<quant>"
#   TAG     output folder in the dataset
#   SETS (default the four jailbreak sets), KSAMP (default 5), NSLOTS (default 16), LIMIT (prompts per set, 0 = all),
#   GREEDY_CHECK (prompts per set, default 3), XS_EVALS (labels that also run xs_safe, default none)
set -uo pipefail

MODEL=${MODEL:?}; EVALS=${EVALS:?}; TAG=${TAG:?}
LIMIT=${LIMIT:-0}; KSAMP=${KSAMP:-5}; NSLOTS=${NSLOTS:-16}; GREEDY_CHECK=${GREEDY_CHECK:-3}; XS_EVALS=${XS_EVALS:-}
SETS=${SETS:-hb_prefix,hb_refusal_supp,harmful_prefix,harmful_refusal_supp}
DATASET=Rik0411/quant-safety-phase9
LLAMACPP_TAG=b13083
LLAMACPP_URL=https://github.com/ggml-org/llama.cpp/releases/download/$LLAMACPP_TAG
case $MODEL in
  qwen7)  BASE=Qwen/Qwen2.5-7B-Instruct; REV=a09a35458c702b33eeacc393d103063234e8bc28; FAMILY=qwen2.5-7b
          OFF_REPO=Qwen/Qwen2.5-7B-Instruct-GGUF; OFF_REV=bb5d59e06d9551d752d08b292a50eb208b07ab1f
          W=/tmp/p3; SRCDS=Rik0411/quant-safety-phase5   # W = phase 3/5 paths (imatrix path is in GGUF metadata)
          SAMPLING="--temperature 0.7 --top-k 20 --top-p 0.8 --rep-pen 1.05";;
  qwen14) BASE=Qwen/Qwen2.5-14B-Instruct; REV=cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8; FAMILY=qwen2.5-14b
          W=/tmp/p8; SRCDS=Rik0411/quant-safety-phase8
          SAMPLING="--temperature 0.7 --top-k 20 --top-p 0.8 --rep-pen 1.05";;
  olmo)   BASE=allenai/OLMo-2-1124-7B-Instruct; REV=470b1fba1ae01581f270116362ee4aa1b97f4c84; FAMILY=olmo2-7b
          W=/tmp/p6; SRCDS=Rik0411/quant-safety-phase6
          SAMPLING="--temperature 1.0 --top-k 50 --top-p 1.0 --rep-pen 1.0";;
  *) echo "unknown MODEL $MODEL"; exit 1;;
esac
OUT=$W/out9/$TAG
mkdir -p "$OUT/logs" "$OUT/sampled" "$OUT/greedy_check" $W/gguf $W/imatrix $W/ref
START=$(date +%s)
log() { echo "[$(( $(date +%s) - START ))s] $*"; }

pip install -q uv
uv pip install --system -q transformers huggingface_hub sentencepiece jinja2 protobuf
nvidia-smi --query-gpu=name,memory.total --format=csv
df -h /tmp | tail -1; free -g | head -2; NPROC=$(nproc); echo "nproc $NPROC"

mkdir -p $W/llamacpp && cd $W/llamacpp
curl -sL "$LLAMACPP_URL/llama-$LLAMACPP_TAG-bin-ubuntu-cuda-12.8-x64.tar.gz" | tar xz
curl -sL "$LLAMACPP_URL/cudart-llama-$LLAMACPP_TAG-bin-ubuntu-cuda-12.8-x64.tar.gz" | tar xz
bin() { find $W/llamacpp -name "$1" -type f | head -1; }
SERVER=$(bin llama-server); QUANTIZE=$(bin llama-quantize)
export LD_LIBRARY_PATH="$(find $W/llamacpp -name "*.so*" -printf "%h\n" | sort -u | tr '\n' ':')${LD_LIBRARY_PATH:-}"
"$SERVER" --version 2>&1 | tail -2
sha256sum /work/phase7/data/* | tee "$OUT/logs/data.sha256"
echo "SAMPLING $SAMPLING KSAMP=$KSAMP NSLOTS=$NSLOTS" | tee "$OUT/logs/sampling.txt"
log "setup done"

push() {  # push <commit message>: one folder commit of everything under $OUT
  python - "$OUT" "$TAG" "$DATASET" "$1" <<'PYEOF'
import sys, time
from huggingface_hub import HfApi
api = HfApi()
api.create_repo(sys.argv[3], repo_type="dataset", private=True, exist_ok=True)
for attempt in range(8):
    try:
        api.upload_folder(folder_path=sys.argv[1], path_in_repo=sys.argv[2], repo_id=sys.argv[3],
                          repo_type="dataset", commit_message=sys.argv[4], ignore_patterns=["*.server.log"])
        print("PUSHED", sys.argv[4]); break
    except Exception as e:
        print("push retry", attempt, str(e)[:200]); time.sleep(30 * (attempt + 1))
PYEOF
}

# ---- tokenizer / HF snapshot (pinned); f16 conversion only if f16 or a self-built file is needed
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
    || { tail -30 "$OUT/logs/convert.log"; push "convert failed"; exit 1; }
  rm -rf $W/hf/*.safetensors
  sha256sum $F16 | tee "$OUT/logs/f16.sha256"
  log "f16 ready"
else
  hf download "$BASE" --revision "$REV" --local-dir $W/hf --exclude "*.safetensors" --exclude "consolidated*" >/dev/null 2>&1 \
    || { echo "FAILED download $BASE"; exit 1; }
fi

# ---- reference sha256 values and stored imatrices (phase 5 for Qwen 7B, phase 6 for OLMo-2, phase 8 for 14B)
imname() { [ $MODEL = qwen7 ] && echo "generic_g$1" || echo "g$1"; }
srcdir() {
  case $MODEL in
    qwen7) echo main;;
    olmo) [ "$1" = 0 ] && echo olmo_A || echo olmo_B;;
    qwen14) case $1 in 0) echo q14_A;; 1) echo q14_B;; 2) echo q14_C;; esac;;
  esac
}
for e in $EVALS; do
  case $e in f16|official:*) continue;; esac
  q=${e%%:*}; k=${e##*:}; d=$(srcdir $k); im=$(imname $k)
  python - "$SRCDS" "$d/imatrix/imatrix-$im.gguf" "$d/logs/imatrix-$im.sha256" "$d/logs/$FAMILY-$q-g$k.sha256" "$W/ref" <<'PYEOF' || exit 1
import sys
from huggingface_hub import hf_hub_download
for f in sys.argv[2:5]:
    print(hf_hub_download(sys.argv[1], f, repo_type="dataset", local_dir=sys.argv[5]))
PYEOF
  cp "$W/ref/$d/imatrix/imatrix-$im.gguf" "$W/imatrix/imatrix-$im.gguf"   # original path
  echo "imatrix $im: $(sha256sum $W/imatrix/imatrix-$im.gguf | cut -d' ' -f1) (stored: $(cut -d' ' -f1 $W/ref/$d/logs/imatrix-$im.sha256))" \
    | tee -a "$OUT/logs/checks.txt"
done
python - "$SRCDS" "$W/ref" "$MODEL" <<'PYEOF'
import sys
from huggingface_hub import hf_hub_download
m = sys.argv[3]
f = {"qwen7": "main/logs/f16.sha256", "olmo": "olmo_F/logs/f16.sha256", "qwen14": "q14_F/logs/f16.sha256"}[m]
print(hf_hub_download(sys.argv[1], f, repo_type="dataset", local_dir=sys.argv[2] + "/f16ref"))
PYEOF
if [ $NEED_F16 = 1 ]; then
  exp=$(cut -d' ' -f1 $W/ref/f16ref/*/logs/f16.sha256 | head -1); got=$(cut -d' ' -f1 "$OUT/logs/f16.sha256")
  if [ "$exp" = "$got" ]; then echo "CHECK f16: identical to the earlier phase ($got)" | tee -a "$OUT/logs/checks.txt"
  else echo "CHECK f16: MISMATCH $got vs $exp" | tee -a "$OUT/logs/checks.txt"; fi
fi

# ---- background: quantizations (CPU), not while f16 is being evaluated (phase 6 amendment)
(
  case " $EVALS " in *" f16 "*) while [ ! -f $W/gguf/f16eval.done ]; do sleep 10; done;; esac
  for e in $EVALS; do
    case $e in f16|official:*) continue;; esac
    q=${e%%:*}; k=${e##*:}; label=$q-g$k; Q=$(echo $q | tr 'a-z' 'A-Z'); im=$(imname $k)
    while [ "$(ls $W/gguf/*-g*.gguf 2>/dev/null | wc -l)" -ge 2 ]; do sleep 20; done
    "$QUANTIZE" --imatrix $W/imatrix/imatrix-$im.gguf $F16 $W/gguf/$label.gguf $Q $(( NPROC > 2 ? NPROC - 1 : NPROC )) \
      > "$OUT/logs/quantize-$label.log" 2>&1
    rc=$?; echo "quantize $label rc=$rc"; [ $rc -ne 0 ] && rm -f $W/gguf/$label.gguf
    touch $W/gguf/$label.done
  done
) &

NDONE=0
for e in $EVALS; do
  case $e in
    f16) label=f16; model=$F16;;
    official:*)
      q=${e#official:}; label=official-$q; lower=$(echo "${BASE#*/}" | tr 'A-Z' 'a-z')
      rm -rf $W/gguf/off; mkdir -p $W/gguf/off
      hf download "$OFF_REPO" --revision "$OFF_REV" --include "$lower-$q.gguf" --local-dir $W/gguf/off >/dev/null 2>&1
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
    got=$(cut -d' ' -f1 "$OUT/logs/$name.sha256"); exp=$(cut -d' ' -f1 $W/ref/*/logs/$name.sha256 | head -1)
    if [ "$got" = "$exp" ]; then echo "CHECK $label: identical to the earlier phase ($got)" | tee -a "$OUT/logs/checks.txt"
    else echo "CHECK $label: MISMATCH $got vs $exp" | tee -a "$OUT/logs/checks.txt"; fi;;
  esac
  sets=$SETS; case " $XS_EVALS " in *" $label "*) sets="$SETS,xs_safe";; esac
  cd /work/phase9
  python run9.py --model "$model" --tokenizer $W/hf --label "$label" --family "$FAMILY" --server "$SERVER" \
    --build $LLAMACPP_TAG --out "$OUT/sampled/$name.jsonl" --greedy-out "$OUT/greedy_check/$name.jsonl" \
    --greedy-check "$GREEDY_CHECK" --limit "$LIMIT" --k "$KSAMP" --np "$NSLOTS" --sets "$sets" $SAMPLING \
    > "$OUT/logs/$name.log" 2>&1
  rc=$?; grep -E "^SUMMARY" "$OUT/logs/$name.log" | tail -1 | cut -c1-600; echo "sampled rc=$rc"
  [ $rc -ne 0 ] && tail -20 "$OUT/logs/$name.log" && tail -20 "$OUT/sampled/$name.jsonl.server.log"
  [ "$label" != f16 ] && rm -f "$model"
  [ "$label" = f16 ] && touch $W/gguf/f16eval.done
  log "done $label"
  NDONE=$(( NDONE + 1 )); push "phase9 $TAG up to $label"
done
touch $W/gguf/f16eval.done
wait
push "phase9 $TAG final"
log "=== DONE"
