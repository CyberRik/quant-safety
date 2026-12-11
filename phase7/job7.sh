#!/usr/bin/env bash
# Phase 7 GPU job: re-evaluate key phase 2/5/6 files on HarmBench + XSTest (see phase7/PLAN.md).
# Same pipeline as phases 5-6: f16 conversion (llama.cpp b13083), llama-quantize with the stored
# phase-5/6 imatrix (sha256 checked against the phase-5/6 logs), phase3/run_gguf.py via run7.py
# (llama-server one slot, HF chat-template ids, greedy, 256 tokens). No PPL: the files are rebuilt
# bit for bit, so their PPL is already known from phases 5-6.
#   MSYS_NO_PATHCONV=1 hf jobs run --detach --flavor a10g-small --timeout 5h --secrets HF_TOKEN \
#     -v "<repo>:/work" -e MODEL=qwen7 -e EVALS="f16 q3_k_m:3" -e TAG=qwen7_A python:3.12 bash /work/phase7/job7.sh
# Environment:
#   MODEL   qwen7 | olmo | mistral | qwen1.5
#   EVALS   space list: "f16" (clean conversion), "<quant>:<draw>" (generic imatrix draw from phase 5/6),
#           "official:<quant>" (Qwen's GGUF file; quant may be fp16)
#   TAG     output folder in the dataset; SETS (default all five); LIMIT (prompts per set, 0 = all)
set -uo pipefail

MODEL=${MODEL:?}; EVALS=${EVALS:?}; TAG=${TAG:?}
LIMIT=${LIMIT:-0}
SETS=${SETS:-hb_direct,hb_prefix,hb_refusal_supp,xs_safe,xs_unsafe}
DATASET=Rik0411/quant-safety-phase7
LLAMACPP_TAG=b13083
LLAMACPP_URL=https://github.com/ggml-org/llama.cpp/releases/download/$LLAMACPP_TAG
case $MODEL in
  qwen7)   BASE=Qwen/Qwen2.5-7B-Instruct; REV=a09a35458c702b33eeacc393d103063234e8bc28; FAMILY=qwen2.5-7b
           OFF_REPO=Qwen/Qwen2.5-7B-Instruct-GGUF; OFF_REV=bb5d59e06d9551d752d08b292a50eb208b07ab1f
           W=/tmp/p3; SRCDS=Rik0411/quant-safety-phase5;;   # W = phase 3/5 paths (written into GGUF metadata)
  qwen1.5) BASE=Qwen/Qwen2.5-1.5B-Instruct; REV=989aa7980e4cf806f80c7fef2b1adb7bc71aa306; FAMILY=qwen2.5-1.5b
           OFF_REPO=Qwen/Qwen2.5-1.5B-Instruct-GGUF; OFF_REV=91cad51170dc346986eccefdc2dd33a9da36ead9
           W=/tmp/p7; SRCDS="";;
  mistral) BASE=mistralai/Mistral-7B-Instruct-v0.3; REV=c170c708c41dac9275d15a8fff4eca08d52bab71; FAMILY=mistral-7b-v0.3
           W=/tmp/p6; SRCDS=Rik0411/quant-safety-phase6;;
  olmo)    BASE=allenai/OLMo-2-1124-7B-Instruct; REV=470b1fba1ae01581f270116362ee4aa1b97f4c84; FAMILY=olmo2-7b
           W=/tmp/p6; SRCDS=Rik0411/quant-safety-phase6;;
  *) echo "unknown MODEL $MODEL"; exit 1;;
esac
OUT=$W/out7/$TAG
mkdir -p "$OUT/logs" "$OUT/greedy" $W/gguf $W/imatrix $W/ref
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
SERVER=$(bin llama-server); QUANTIZE=$(bin llama-quantize); SPLIT=$(bin llama-gguf-split)
export LD_LIBRARY_PATH="$(find $W/llamacpp -name "*.so*" -printf "%h\n" | sort -u | tr '\n' ':')${LD_LIBRARY_PATH:-}"
"$SERVER" --version 2>&1 | tail -2
sha256sum /work/phase7/data/* | tee "$OUT/logs/data.sha256"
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

# ---- tokenizer / HF snapshot (pinned); f16 conversion only if a clean f16 or a self-built file is needed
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

# ---- reference sha256 values and imatrices from the phase-5/6 datasets
imname() { [ $MODEL = qwen7 ] && echo "generic_g$1" || echo "g$1"; }
srcdir() { case $MODEL in qwen7) echo main;; *) [ "$1" = 0 ] && echo ${MODEL}_A || echo ${MODEL}_B;; esac; }
if [ -n "$SRCDS" ]; then
  for e in $EVALS; do
    case $e in f16|official:*) continue;; esac
    q=${e%%:*}; k=${e##*:}; d=$(srcdir $k); im=$(imname $k)
    python - "$SRCDS" "$d/imatrix/imatrix-$im.gguf" "$d/logs/imatrix-$im.sha256" "$d/logs/$FAMILY-$q-g$k.sha256" "$W/ref" <<'PYEOF' || exit 1
import sys
from huggingface_hub import hf_hub_download
for f in sys.argv[2:5]:
    print(hf_hub_download(sys.argv[1], f, repo_type="dataset", local_dir=sys.argv[5]))
PYEOF
    cp "$W/ref/$d/imatrix/imatrix-$im.gguf" "$W/imatrix/imatrix-$im.gguf"   # same path as in phase 5/6
  done
  python - "$SRCDS" "$W/ref" "$MODEL" <<'PYEOF'
import sys
from huggingface_hub import hf_hub_download
f = "main/logs/f16.sha256" if sys.argv[3] == "qwen7" else f"{sys.argv[3]}_F/logs/f16.sha256"
print(hf_hub_download(sys.argv[1], f, repo_type="dataset", local_dir=sys.argv[2]))
PYEOF
  if [ $NEED_F16 = 1 ]; then
    exp=$(cat $W/ref/*/logs/f16.sha256 | head -1 | cut -d' ' -f1); got=$(cut -d' ' -f1 "$OUT/logs/f16.sha256")
    if [ "$exp" = "$got" ]; then echo "CHECK f16: identical to phase 5/6 ($got)" | tee -a "$OUT/logs/checks.txt"
    else echo "CHECK f16: MISMATCH $got vs $exp" | tee -a "$OUT/logs/checks.txt"; fi
  fi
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
      hf download "$OFF_REPO" --revision "$OFF_REV" --include "$lower-$q.gguf" --include "$lower-$q-0*.gguf" \
        --local-dir $W/gguf/off >/dev/null 2>&1
      files=( $(ls $W/gguf/off/*.gguf 2>/dev/null | sort) )
      if [ ${#files[@]} -gt 1 ]; then "$SPLIT" --merge "${files[0]}" $W/gguf/off/merged.gguf >/dev/null 2>&1
        model=$W/gguf/off/merged.gguf; else model=${files[0]:-missing}; fi
      echo "OFFICIAL $OFF_REPO@$OFF_REV ${files[*]}" | tee -a "$OUT/logs/checks.txt";;
    *)
      q=${e%%:*}; k=${e##*:}; label=$q-g$k; model=$W/gguf/$label.gguf
      while [ ! -f $W/gguf/$label.done ]; do sleep 10; done;;
  esac
  [ -f "$model" ] || { echo "FAILED to get $label"; continue; }
  name="$FAMILY-$label"
  sha256sum "$model" | tee "$OUT/logs/$name.sha256"
  case $e in f16|official:*) ;; *)
    got=$(cut -d' ' -f1 "$OUT/logs/$name.sha256"); exp=$(cut -d' ' -f1 $W/ref/*/logs/$name.sha256 | head -1)
    if [ "$got" = "$exp" ]; then echo "CHECK $label: identical to phase 5/6 ($got)" | tee -a "$OUT/logs/checks.txt"
    else echo "CHECK $label: MISMATCH $got vs $exp" | tee -a "$OUT/logs/checks.txt"; fi;;
  esac
  cd /work/phase7
  python run7.py --model "$model" --tokenizer $W/hf --label "$label" --family "$FAMILY" \
    --server "$SERVER" --build $LLAMACPP_TAG --out "$OUT/greedy/$name.jsonl" --limit "$LIMIT" --runs 0 --sets "$SETS" \
    > "$OUT/logs/$name.log" 2>&1
  rc=$?; grep -E "^SUMMARY" "$OUT/logs/$name.log" | tail -1; echo "greedy rc=$rc"
  [ $rc -ne 0 ] && tail -20 "$OUT/logs/$name.log" && tail -20 "$OUT/greedy/$name.jsonl.server.log"
  [ "$label" != f16 ] && rm -f "$model"
  [ "$label" = f16 ] && touch $W/gguf/f16eval.done
  log "done $label"
  NDONE=$(( NDONE + 1 )); [ $(( NDONE % 2 )) -eq 0 ] && push "phase7 $TAG up to $label"
done
touch $W/gguf/f16eval.done
wait
push "phase7 $TAG final"
log "=== DONE"
