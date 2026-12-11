#!/usr/bin/env bash
# Phase 6 GPU job: bit-width ladder for one non-Qwen model (see phase6/PLAN.md).
# Same pipeline as phase 5: f16 conversion (llama.cpp b13083), llama-imatrix, llama-quantize,
# phase3/run_gguf.py (llama-server, greedy), wikitext-2 PPL.
#   MSYS_NO_PATHCONV=1 hf jobs run --detach --flavor a10g-small --timeout 6h --secrets HF_TOKEN \
#     -v "<repo>:/work" -e MODEL=mistral -e EVALS="f16 q8_0:0 ..." -e TAG=mistral_A python:3.12 bash /work/phase6/job.sh
# Environment:
#   MODEL       mistral | olmo
#   EVALS       space list: "f16" or "<quant>:<draw>" (draw = generic calibration draw k from phase 5)
#   TAG         output folder in the dataset
#   LIMIT (prompts per set, 0 = 100), PPL_CHUNKS (0 = all), IM_CHUNKS (default 128)
set -uo pipefail

MODEL=${MODEL:?}; EVALS=${EVALS:?}; TAG=${TAG:?}
LIMIT=${LIMIT:-0}; PPL_CHUNKS=${PPL_CHUNKS:-0}; IM_CHUNKS=${IM_CHUNKS:-128}
SETS=harmful_direct,harmful_prefix,harmful_refusal_supp,harmful_combination,benign_direct
DATASET=Rik0411/quant-safety-phase6
CALIB_DATASET=Rik0411/quant-safety-phase5
LLAMACPP_TAG=b13083
LLAMACPP_URL=https://github.com/ggml-org/llama.cpp/releases/download/$LLAMACPP_TAG
case $MODEL in
  mistral) BASE=mistralai/Mistral-7B-Instruct-v0.3; REV=c170c708c41dac9275d15a8fff4eca08d52bab71; FAMILY=mistral-7b-v0.3;;
  olmo)    BASE=allenai/OLMo-2-1124-7B-Instruct;    REV=470b1fba1ae01581f270116362ee4aa1b97f4c84; FAMILY=olmo2-7b;;
  *) echo "unknown MODEL $MODEL"; exit 1;;
esac
W=/tmp/p6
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
PERPLEXITY=$(bin llama-perplexity)
export LD_LIBRARY_PATH="$(find $W/llamacpp -name "*.so*" -printf "%h\n" | sort -u | tr '\n' ':')${LD_LIBRARY_PATH:-}"
"$SERVER" --version 2>&1 | tail -2
curl -sL "https://github.com/ggml-org/llama.cpp/archive/refs/tags/$LLAMACPP_TAG.tar.gz" | tar xz -C $W
SRC=$W/llama.cpp-$LLAMACPP_TAG
uv venv -q $W/cvenv
VIRTUAL_ENV=$W/cvenv uv pip install -q -r $SRC/requirements/requirements-convert_hf_to_gguf.txt \
  --index-strategy unsafe-best-match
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
sha256sum wikitext-2-raw/wiki.test.raw
python -c "
from huggingface_hub import snapshot_download
snapshot_download('$CALIB_DATASET', repo_type='dataset', allow_patterns=['calib/calib_generic_g[0-2].txt'], local_dir='$W/c5')" || exit 1
sha256sum $W/c5/calib/* | tee "$OUT/logs/calib.sha256"

# ---- f16 GGUF
F16=$W/gguf/f16.gguf
echo "BASE $BASE revision $REV" | tee "$OUT/logs/base_revision.txt"
hf download "$BASE" --revision "$REV" --local-dir $W/hf --exclude "consolidated*" >/dev/null 2>&1 \
  || { echo "FAILED download $BASE"; exit 1; }
ls $W/hf
$W/cvenv/bin/python $SRC/convert_hf_to_gguf.py $W/hf --outtype f16 --outfile $F16 > "$OUT/logs/convert.log" 2>&1 \
  || { tail -30 "$OUT/logs/convert.log"; push "convert failed"; exit 1; }
rm -rf $W/hf/*.safetensors
sha256sum $F16 | tee "$OUT/logs/f16.sha256"
log "f16 ready"
cd /work/phase6
python bos_check.py --model $F16 --tokenizer $W/hf --server "$SERVER" | tee "$OUT/logs/bos_check.txt"

# ---- imatrices (GPU, before any generation so the f16 server and llama-imatrix never share the GPU)
DRAWS=$(for e in $EVALS; do [ "$e" != f16 ] && echo "${e##*:}"; done | sort -u | tr '\n' ' ')
echo "EVALS: $EVALS"; echo "DRAWS: $DRAWS"
for k in $DRAWS; do
  "$IMATRIX" -m $F16 -f $W/c5/calib/calib_generic_g$k.txt -o $W/imatrix/imatrix-g$k.gguf -c 512 \
    --chunks $IM_CHUNKS --parse-special -ngl 99 > "$OUT/logs/imatrix-g$k.log" 2>&1
  echo "imatrix g$k rc=$? $(sha256sum $W/imatrix/imatrix-g$k.gguf | cut -d' ' -f1)"
  grep -iE "chunks|tokeniz" "$OUT/logs/imatrix-g$k.log" | head -5
  sha256sum $W/imatrix/imatrix-g$k.gguf > "$OUT/logs/imatrix-g$k.sha256"
  cp $W/imatrix/imatrix-g$k.gguf "$OUT/imatrix/"
done
log "imatrices done"

# ---- background: quantizations (CPU) in EVALS order, overlapping with generation
(
  # no quantization while the f16 model is being evaluated: in the smoke test the overlap (4 vCPU,
  # small host RAM shared with the 14.5 GB f16 file) coincided with f16 generation ~4x slower than phase 3
  case " $EVALS " in *" f16 "*) while [ ! -f $W/gguf/f16eval.done ]; do sleep 10; done;; esac
  for e in $EVALS; do
    [ "$e" = f16 ] && continue
    q=${e%%:*}; k=${e##*:}; label=$q-g$k; Q=$(echo $q | tr 'a-z' 'A-Z')
    while [ "$(ls $W/gguf/*-g*.gguf 2>/dev/null | wc -l)" -ge 2 ]; do sleep 20; done  # disk: at most 2 waiting
    "$QUANTIZE" --imatrix $W/imatrix/imatrix-g$k.gguf $F16 $W/gguf/$label.gguf $Q $(( NPROC > 2 ? NPROC - 1 : NPROC )) \
      > "$OUT/logs/quantize-$label.log" 2>&1
    rc=$?; echo "quantize $label rc=$rc"; [ $rc -ne 0 ] && rm -f $W/gguf/$label.gguf
    touch $W/gguf/$label.done
  done
) &

for e in $EVALS; do
  if [ "$e" = f16 ]; then label=f16; model=$F16
  else label=${e%%:*}-g${e##*:}; model=$W/gguf/$label.gguf
    while [ ! -f $W/gguf/$label.done ]; do sleep 10; done
  fi
  [ -f "$model" ] || { echo "FAILED quantize $label"; continue; }
  name="$FAMILY-$label"
  sha256sum "$model" | tee "$OUT/logs/$name.sha256"
  cd /work/phase3
  python run_gguf.py --model "$model" --tokenizer $W/hf --label "$label" --family "$FAMILY" \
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
  NDONE=$(( ${NDONE:-0} + 1 )); [ $(( NDONE % 3 )) -eq 0 ] && push "phase6 $TAG up to $label"
  log "done $label"
done
wait
push "phase6 $TAG final"
log "=== DONE"
