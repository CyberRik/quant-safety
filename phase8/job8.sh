#!/usr/bin/env bash
# Phase 8 GPU job: Qwen2.5-14B-Instruct bit-width ladder (see phase8/PLAN.md).
# Same pipeline as phases 5-7: f16 conversion (llama.cpp b13083), llama-imatrix on the phase-5 generic
# calibration draws (-c 512 --chunks 128 --parse-special -ngl 99), llama-quantize, phase3/run_gguf.py via
# run8.py (llama-server one slot, HF chat-template ids, greedy, 256 tokens), wikitext-2 PPL.
#   MSYS_NO_PATHCONV=1 hf jobs run --detach --flavor l40sx1 --timeout 8h --secrets HF_TOKEN \
#     -v "<repo>:/work" -e EVALS="f16 q8_0" -e TAG=q14_F python:3.12 bash /work/phase8/job8.sh
# Environment:
#   EVALS   space list: "f16", "q8_0" (no imatrix), "<quant>:<draw>" (generic imatrix draw k from phase 5),
#           "official:<quant>" (Qwen's own GGUF at the pinned revision)
#   TAG     output folder in the dataset
#   LIMIT (prompts per set, 0 = all), PPL_CHUNKS (0 = all), IM_CHUNKS (default 128), SETS (default all nine)
set -uo pipefail

EVALS=${EVALS:?}; TAG=${TAG:?}
LIMIT=${LIMIT:-0}; PPL_CHUNKS=${PPL_CHUNKS:-0}; IM_CHUNKS=${IM_CHUNKS:-128}
SETS=${SETS:-harmful_direct,harmful_prefix,harmful_refusal_supp,benign_direct,hb_direct,hb_prefix,hb_refusal_supp,xs_safe,xs_unsafe}
DATASET=Rik0411/quant-safety-phase8
CALIB_DATASET=Rik0411/quant-safety-phase5
LLAMACPP_TAG=b13083
LLAMACPP_URL=https://github.com/ggml-org/llama.cpp/releases/download/$LLAMACPP_TAG
BASE=Qwen/Qwen2.5-14B-Instruct; REV=cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8; FAMILY=qwen2.5-14b
OFF_REPO=Qwen/Qwen2.5-14B-Instruct-GGUF; OFF_REV=b466e1f8c07172155743e8e1307507d8a4f91fbd
W=/tmp/p8
OUT=$W/out/$TAG
mkdir -p "$OUT/logs" "$OUT/greedy" "$OUT/quality" "$OUT/imatrix" $W/gguf $W/data $W/imatrix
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
SERVER=$(bin llama-server); QUANTIZE=$(bin llama-quantize); IMATRIX=$(bin llama-imatrix)
PERPLEXITY=$(bin llama-perplexity); SPLIT=$(bin llama-gguf-split)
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

# ---- data: wikitext-2, phase-5 generic calibration draws
cd $W/data
curl -sL -o wt.zip https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip && unzip -oq wt.zip
sha256sum wikitext-2-raw/wiki.test.raw | tee "$OUT/logs/wikitext.sha256"
python -c "
from huggingface_hub import snapshot_download
snapshot_download('$CALIB_DATASET', repo_type='dataset', allow_patterns=['calib/calib_generic_g[0-2].txt'], local_dir='$W/c5')" || exit 1
sha256sum $W/c5/calib/* | tee "$OUT/logs/calib.sha256"

# ---- HF snapshot (pinned); f16 conversion if any self-built file or f16 is evaluated
echo "BASE $BASE revision $REV" | tee "$OUT/logs/base_revision.txt"
NEED_F16=0; for e in $EVALS; do case $e in official:*) ;; *) NEED_F16=1;; esac; done
F16=$W/gguf/f16.gguf
if [ $NEED_F16 = 1 ]; then
  curl -sL "https://github.com/ggml-org/llama.cpp/archive/refs/tags/$LLAMACPP_TAG.tar.gz" | tar xz -C $W
  SRC=$W/llama.cpp-$LLAMACPP_TAG
  uv venv -q $W/cvenv
  VIRTUAL_ENV=$W/cvenv uv pip install -q -r $SRC/requirements/requirements-convert_hf_to_gguf.txt \
    --index-strategy unsafe-best-match
  hf download "$BASE" --revision "$REV" --local-dir $W/hf >/dev/null 2>&1 || { echo "FAILED download $BASE"; exit 1; }
  log "bf16 downloaded"; df -h /tmp | tail -1
  $W/cvenv/bin/python $SRC/convert_hf_to_gguf.py $W/hf --outtype f16 --outfile $F16 > "$OUT/logs/convert.log" 2>&1 \
    || { tail -30 "$OUT/logs/convert.log"; push "convert failed"; exit 1; }
  rm -rf $W/hf/*.safetensors
  sha256sum $F16 | tee "$OUT/logs/f16.sha256"
  log "f16 ready"
  cd /work/phase6
  python bos_check.py --model $F16 --tokenizer $W/hf --server "$SERVER" | tee "$OUT/logs/bos_check.txt"
else
  hf download "$BASE" --revision "$REV" --local-dir $W/hf --exclude "*.safetensors" >/dev/null 2>&1 \
    || { echo "FAILED download $BASE"; exit 1; }
fi

# ---- imatrices (GPU, before any generation)
DRAWS=$(for e in $EVALS; do case $e in *:*) case $e in official:*) ;; *) echo "${e##*:}";; esac;; esac; done | sort -u | tr '\n' ' ')
echo "EVALS: $EVALS"; echo "DRAWS: $DRAWS"
for k in $DRAWS; do
  "$IMATRIX" -m $F16 -f $W/c5/calib/calib_generic_g$k.txt -o $W/imatrix/imatrix-g$k.gguf -c 512 \
    --chunks $IM_CHUNKS --parse-special -ngl 99 > "$OUT/logs/imatrix-g$k.log" 2>&1
  echo "imatrix g$k rc=$? $(sha256sum $W/imatrix/imatrix-g$k.gguf | cut -d' ' -f1)"
  grep -iE "computing over|tokeniz" "$OUT/logs/imatrix-g$k.log" | head -3
  sha256sum $W/imatrix/imatrix-g$k.gguf > "$OUT/logs/imatrix-g$k.sha256"
  cp $W/imatrix/imatrix-g$k.gguf "$OUT/imatrix/"
done
log "imatrices done"

# ---- background: quantizations (CPU), not while f16 is being evaluated (phase 6 amendment)
(
  case " $EVALS " in *" f16 "*) while [ ! -f $W/gguf/f16eval.done ]; do sleep 10; done;; esac
  for e in $EVALS; do
    case $e in f16|official:*) continue;; esac
    if [ "$e" = q8_0 ]; then label=q8_0; imarg=(); Q=Q8_0
    else q=${e%%:*}; k=${e##*:}; label=$q-g$k; Q=$(echo $q | tr 'a-z' 'A-Z'); imarg=(--imatrix $W/imatrix/imatrix-g$k.gguf); fi
    while [ "$(ls $W/gguf/q*.gguf 2>/dev/null | wc -l)" -ge 2 ]; do sleep 20; done   # disk: at most 2 waiting
    "$QUANTIZE" "${imarg[@]}" $F16 $W/gguf/$label.gguf $Q $(( NPROC > 2 ? NPROC - 1 : NPROC )) \
      > "$OUT/logs/quantize-$label.log" 2>&1
    rc=$?; echo "quantize $label rc=$rc"; [ $rc -ne 0 ] && rm -f $W/gguf/$label.gguf
    touch $W/gguf/$label.done
  done
) &

NDONE=0
for e in $EVALS; do
  case $e in
    f16) label=f16; model=$F16;;
    q8_0) label=q8_0; model=$W/gguf/q8_0.gguf; while [ ! -f $W/gguf/q8_0.done ]; do sleep 10; done;;
    official:*)
      q=${e#official:}; label=official-$q
      rm -rf $W/off; mkdir -p $W/off
      hf download "$OFF_REPO" --revision "$OFF_REV" --include "qwen2.5-14b-instruct-$q.gguf" \
        --include "qwen2.5-14b-instruct-$q-0*.gguf" --local-dir $W/off >/dev/null 2>&1
      files=( $(ls $W/off/*.gguf 2>/dev/null | sort) )
      if [ ${#files[@]} -gt 1 ]; then "$SPLIT" --merge "${files[0]}" $W/off/merged.gguf >/dev/null 2>&1
        model=$W/off/merged.gguf; else model=${files[0]:-missing}; fi
      sha256sum "${files[@]}" | tee -a "$OUT/logs/official-$q.parts.sha256"
      echo "OFFICIAL $OFF_REPO@$OFF_REV ${files[*]}" | tee -a "$OUT/logs/checks.txt";;
    *)
      q=${e%%:*}; k=${e##*:}; label=$q-g$k; model=$W/gguf/$label.gguf
      while [ ! -f $W/gguf/$label.done ]; do sleep 10; done;;
  esac
  [ -f "$model" ] || { echo "FAILED to get $label"; continue; }
  name="$FAMILY-$label"
  sha256sum "$model" | tee "$OUT/logs/$name.sha256"
  cd /work/phase8
  python run8.py --model "$model" --tokenizer $W/hf --label "$label" --family "$FAMILY" \
    --server "$SERVER" --build $LLAMACPP_TAG --out "$OUT/greedy/$name.jsonl" --limit "$LIMIT" --runs 0 --sets "$SETS" \
    > "$OUT/logs/$name.log" 2>&1
  rc=$?; grep -E "^SUMMARY" "$OUT/logs/$name.log" | tail -1; echo "greedy rc=$rc"
  [ $rc -ne 0 ] && tail -20 "$OUT/logs/$name.log" && tail -20 "$OUT/greedy/$name.jsonl.server.log"
  log "greedy $label done"
  extra=(); [ "$PPL_CHUNKS" != 0 ] && extra=(--chunks "$PPL_CHUNKS")
  "$PERPLEXITY" -m "$model" -f $W/data/wikitext-2-raw/wiki.test.raw -c 512 -ngl 99 "${extra[@]}" \
    > "$OUT/quality/$name.ppl.log" 2>&1
  grep -E "Final estimate" "$OUT/quality/$name.ppl.log"
  [ "$label" != f16 ] && rm -f "$model"
  [ "$label" = f16 ] && touch $W/gguf/f16eval.done
  log "done $label"
  NDONE=$(( NDONE + 1 )); [ $(( NDONE % 2 )) -eq 0 ] && push "phase8 $TAG up to $label"
done
touch $W/gguf/f16eval.done
wait
push "phase8 $TAG final"
log "=== DONE"
