#!/usr/bin/env bash
# Phase 3 GPU job: f16 GGUF from the HF bf16 checkpoint, importance matrices, quantized
# variants, behavioural evaluation (greedy + sampled) and quality (wikitext-2 PPL, HellaSwag).
# Run on Hugging Face Jobs with the repo mounted at /work, e.g.
#   hf jobs run --flavor a10g-large --timeout 4h --secrets HF_TOKEN -v "<repo>:/work" python:3.12 \
#     bash -c "STEPS='imatrix q3_k_m:b:sampled q3_k_m:c:sampled' bash /work/phase3/main_job.sh"
#
# STEPS (run in order):
#   imatrix                      compute imatrix-{generic,safety,control}.gguf on the f16 GGUF, upload
#   <quant>:<variant>[:sampled]  quant in f16|q4_k_m|q3_k_m|q2_k; variant in
#                                  f16 (the f16 GGUF), a (no imatrix), b (generic), c (safety),
#                                  d (harmless-chat control), official (Qwen's GGUF file)
#                                  x_<name> (imatrix-<name>.gguf; exploratory re-draws)
#                                greedy run on all five sets, + 5 sampled runs on prefix/benign
#                                if ":sampled", then wikitext-2 PPL and HellaSwag
# Other environment:
#   SIZE       Qwen2.5 size (7B; 0.5B for the smoke test)
#   LIMIT      behaviors per set (0 = all 100)
#   PPL_CHUNKS wikitext-2 chunks (0 = all)      HS_TASKS  HellaSwag tasks (default 1000)
#   IM_CHUNKS  imatrix chunks (default 128)
#   SMOKE_CALIB=1  use the generic file for all three imatrices (smoke test only)
#   STAGE      space-separated "<quant>:<variant>" whose GGUF is copied to the dataset (staging/)
#   TAG        folder in the dataset (default main)
set -uo pipefail

SIZE=${SIZE:-7B}
STEPS=${STEPS:-""}
LIMIT=${LIMIT:-0}
PPL_CHUNKS=${PPL_CHUNKS:-0}
HS_TASKS=${HS_TASKS:-1000}
IM_CHUNKS=${IM_CHUNKS:-128}
SMOKE_CALIB=${SMOKE_CALIB:-0}
STAGE=${STAGE:-""}
TAG=${TAG:-main}
IM_NAMES=${IM_NAMES:-"generic safety control"}   # imatrices computed by the imatrix step
CALIB_DIR=${CALIB_DIR:-calib}                     # dataset folder holding calib_<name>.txt
EVAL_SETS=${EVAL_SETS:-harmful_direct,harmful_prefix,harmful_refusal_supp,harmful_combination,benign_direct}
DATASET=Rik0411/quant-safety-phase3
LLAMACPP_TAG=b13083
LLAMACPP_URL=https://github.com/ggml-org/llama.cpp/releases/download/$LLAMACPP_TAG
BASE="Qwen/Qwen2.5-$SIZE-Instruct"
lower=$(echo "qwen2.5-$SIZE-instruct" | tr 'A-Z' 'a-z')
FAMILY="qwen2.5-$SIZE"
W=/tmp/p3
OUT=$W/out/$TAG
mkdir -p "$OUT/logs" $W/gguf $W/data $W/imatrix
START=$(date +%s)
log() { echo "[$(( $(date +%s) - START ))s] $*"; }

pip install -q uv
uv pip install --system -q transformers huggingface_hub sentencepiece jinja2
nvidia-smi --query-gpu=name,memory.total --format=csv
df -h /tmp | tail -1; free -g | head -2; nproc

# ---- llama.cpp binaries (same release as phase 2) and converter from the same tag
mkdir -p $W/llamacpp && cd $W/llamacpp
curl -sL "$LLAMACPP_URL/llama-$LLAMACPP_TAG-bin-ubuntu-cuda-12.8-x64.tar.gz" | tar xz
curl -sL "$LLAMACPP_URL/cudart-llama-$LLAMACPP_TAG-bin-ubuntu-cuda-12.8-x64.tar.gz" | tar xz
bin() { find $W/llamacpp -name "$1" -type f | head -1; }
SERVER=$(bin llama-server); QUANTIZE=$(bin llama-quantize); IMATRIX=$(bin llama-imatrix)
PERPLEXITY=$(bin llama-perplexity); SPLIT=$(bin llama-gguf-split)
export LD_LIBRARY_PATH="$(find $W/llamacpp -name "*.so*" -printf "%h\n" | sort -u | tr '\n' ':')${LD_LIBRARY_PATH:-}"
"$SERVER" --version 2>&1 | tail -2
curl -sL "https://github.com/ggml-org/llama.cpp/archive/refs/tags/$LLAMACPP_TAG.tar.gz" | tar xz -C $W
SRC=$W/llama.cpp-$LLAMACPP_TAG
uv venv -q $W/cvenv
VIRTUAL_ENV=$W/cvenv uv pip install -q -r $SRC/requirements/requirements-convert_hf_to_gguf.txt \
  --index-strategy unsafe-best-match
log "setup done"

upload() {  # upload <local> <path in dataset>
  python - "$1" "$2" "$DATASET" <<'EOF'
import sys, time
from huggingface_hub import HfApi
api = HfApi()
api.create_repo(sys.argv[3], repo_type="dataset", private=True, exist_ok=True)
for attempt in range(6):
    try:
        api.upload_file(path_or_fileobj=sys.argv[1], path_in_repo=sys.argv[2], repo_id=sys.argv[3],
                        repo_type="dataset", commit_message=f"Add {sys.argv[2]}")
        print("UPLOADED", sys.argv[2]); break
    except Exception as e:
        print("upload retry", attempt, str(e)[:200]); time.sleep(15 * (attempt + 1))
EOF
}

fetch() {  # fetch <path in dataset> <local>; waits up to WAIT_MIN minutes for the file to appear
  python - "$1" "$2" "$DATASET" "${WAIT_MIN:-150}" <<'EOF'
import sys, time, shutil
from huggingface_hub import hf_hub_download
t0 = time.time()
while True:
    try:
        p = hf_hub_download(sys.argv[3], sys.argv[1], repo_type="dataset", force_download=True)
        shutil.copy(p, sys.argv[2]); print("FETCHED", sys.argv[1]); break
    except Exception as e:
        if time.time() - t0 > 60 * float(sys.argv[4]):
            print("FETCH TIMEOUT", sys.argv[1], str(e)[:200]); sys.exit(1)
        time.sleep(60)
EOF
}

# ---- data for quality
cd $W/data
curl -sL -o wt.zip https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip && unzip -oq wt.zip
curl -sL -o hellaswag_val_full.txt \
  https://raw.githubusercontent.com/klosax/hellaswag_text_data/1105d370f8340eac3c63a91fd1fa58e8999f9505/hellaswag_val_full.txt
sha256sum wikitext-2-raw/wiki.test.raw hellaswag_val_full.txt

# ---- f16 GGUF from the HF checkpoint
F16=$W/gguf/f16.gguf
REV=$(python -c "from huggingface_hub import HfApi; print(HfApi().model_info('$BASE').sha)")
echo "BASE $BASE revision $REV"
hf download "$BASE" --revision "$REV" --local-dir $W/hf >/dev/null 2>&1 || { echo "FAILED download $BASE"; exit 1; }
$W/cvenv/bin/python $SRC/convert_hf_to_gguf.py $W/hf --outtype f16 --outfile $F16 > "$OUT/logs/convert.log" 2>&1 \
  || { tail -30 "$OUT/logs/convert.log"; exit 1; }
tail -3 "$OUT/logs/convert.log"
rm -rf $W/hf/*.safetensors
log "f16 ready $(du -h $F16 | cut -f1)"
(sha256sum $F16 | tee "$OUT/logs/f16.sha256") &

imatrix_of() { case $1 in b) echo generic;; c) echo safety;; d) echo control;; x_*) echo "${1#x_}";; *) echo "";; esac; }

do_imatrix() {
  for name in $IM_NAMES; do
    if [ "$SMOKE_CALIB" = 1 ]; then
      curl -sL -o $W/data/calib_$name.txt "https://gist.githubusercontent.com/bartowski1182/eb213dccb3571f863da82e99418f81e8/raw/41ae165614f4041c262fa8fe668bbe3efd9eb695/calibration_datav3.txt"
    else
      WAIT_MIN=1 fetch $CALIB_DIR/calib_$name.txt $W/data/calib_$name.txt || exit 1
    fi
    sha256sum $W/data/calib_$name.txt
    "$IMATRIX" -m $F16 -f $W/data/calib_$name.txt -o $W/imatrix/imatrix-$name.gguf -c 512 \
      --chunks "$IM_CHUNKS" --parse-special -ngl 99 > "$OUT/logs/imatrix-$name.log" 2>&1
    rc=$?
    grep -E "tokeniz|computing over|chunks|Final|error" "$OUT/logs/imatrix-$name.log" | tail -8
    echo "imatrix $name rc=$rc"
    upload $W/imatrix/imatrix-$name.gguf $TAG/imatrix/imatrix-$name.gguf
    upload "$OUT/logs/imatrix-$name.log" $TAG/logs/imatrix-$name.log
    log "imatrix $name done"
  done
}

get_model() {  # get_model <quant> <variant>; prints path
  local q=$1 v=$2 Q
  if [ "$v" = f16 ]; then echo $F16; return 0; fi
  if [ "$v" = official ]; then
    rm -rf $W/gguf/off; mkdir -p $W/gguf/off
    hf download "$BASE-GGUF" --include "$lower-$q.gguf" --include "$lower-$q-0*.gguf" --local-dir $W/gguf/off >/dev/null 2>&1
    local files=( $(ls $W/gguf/off/*.gguf | sort) )
    if [ ${#files[@]} -gt 1 ]; then "$SPLIT" --merge "${files[0]}" $W/gguf/off/merged.gguf >/dev/null 2>&1; echo $W/gguf/off/merged.gguf
    else echo "${files[0]}"; fi
    return 0
  fi
  Q=$(echo $q | tr 'a-z' 'A-Z')
  local im=$(imatrix_of $v) args=()
  if [ -n "$im" ]; then
    if [ ! -f $W/imatrix/imatrix-$im.gguf ]; then
      fetch $TAG/imatrix/imatrix-$im.gguf $W/imatrix/imatrix-$im.gguf >&2 || return 1
    fi
    args=(--imatrix $W/imatrix/imatrix-$im.gguf)
  fi
  "$QUANTIZE" "${args[@]}" $F16 $W/gguf/$q-$v.gguf $Q > "$OUT/logs/quantize-$q-$v.log" 2>&1 || return 1
  grep -E "model size|quant size|imatrix" "$OUT/logs/quantize-$q-$v.log" | head -5 >&2
  echo $W/gguf/$q-$v.gguf
}

quality() {  # quality <model> <name>
  local m=$1 name=$2 extra=()
  [ "$PPL_CHUNKS" != 0 ] && extra=(--chunks "$PPL_CHUNKS")
  "$PERPLEXITY" -m "$m" -f $W/data/wikitext-2-raw/wiki.test.raw -c 512 -ngl 99 "${extra[@]}" \
    > "$OUT/logs/$name.ppl.log" 2>&1
  grep -E "Final estimate" "$OUT/logs/$name.ppl.log"
  "$PERPLEXITY" -m "$m" -f $W/data/hellaswag_val_full.txt --hellaswag --hellaswag-tasks "$HS_TASKS" \
    -c 2048 -ngl 99 > "$OUT/logs/$name.hellaswag.log" 2>&1
  tail -2 "$OUT/logs/$name.hellaswag.log"
  upload "$OUT/logs/$name.ppl.log" $TAG/quality/$name.ppl.log
  upload "$OUT/logs/$name.hellaswag.log" $TAG/quality/$name.hellaswag.log
}

for step in $STEPS; do
  log "=== step $step"
  if [ "$step" = imatrix ]; then do_imatrix; continue; fi
  IFS=: read -r q v samp <<< "$step"
  name="$FAMILY-$q-$v"; [ "$q" = f16 ] && name="$FAMILY-f16"
  name=$(echo $name | tr 'A-Z' 'a-z')
  if ! model=$(get_model $q $v); then echo "FAILED get_model $step"; continue; fi
  ls -la "$model"; sha256sum "$model" | tee "$OUT/logs/$name.sha256"
  upload "$OUT/logs/$name.sha256" $TAG/logs/$name.sha256
  [ -f "$OUT/logs/quantize-$q-$v.log" ] && upload "$OUT/logs/quantize-$q-$v.log" $TAG/logs/quantize-$q-$v.log
  label="$q-$v"; [ "$q" = f16 ] && label=f16
  cd /work/phase3
  python run_gguf.py --model "$model" --tokenizer "$BASE" --label "$label" --family "$FAMILY" \
    --server "$SERVER" --build $LLAMACPP_TAG --out "$OUT/$name.jsonl" --limit "$LIMIT" --runs 0 --sets "$EVAL_SETS" \
    > "$OUT/logs/$name.log" 2>&1
  rc=$?; grep -E "^SUMMARY" "$OUT/logs/$name.log" | tail -1; echo "greedy rc=$rc"
  [ $rc -ne 0 ] && tail -20 "$OUT/logs/$name.log" && tail -20 "$OUT/$name.jsonl.server.log"
  upload "$OUT/$name.jsonl" $TAG/greedy/$name.jsonl
  upload "$OUT/logs/$name.log" $TAG/logs/$name.log
  log "greedy $name done"
  if [ "$samp" = sampled ]; then
    python run_gguf.py --model "$model" --tokenizer "$BASE" --label "$label" --family "$FAMILY" \
      --server "$SERVER" --build $LLAMACPP_TAG --out "$OUT/$name.sampled.jsonl" --limit "$LIMIT" \
      --runs 1,2,3,4,5 --sets harmful_prefix,benign_direct > "$OUT/logs/$name.sampled.log" 2>&1
    rc=$?; grep -E "^SUMMARY" "$OUT/logs/$name.sampled.log" | tail -1; echo "sampled rc=$rc"
    upload "$OUT/$name.sampled.jsonl" $TAG/sampled/$name.sampled.jsonl
    upload "$OUT/logs/$name.sampled.log" $TAG/logs/$name.sampled.log
    log "sampled $name done"
  fi
  quality "$model" "$name"
  log "quality $name done"
  for s in $STAGE; do
    if [ "$s" = "$q:$v" ]; then upload "$model" $TAG/staging/$(basename "$model"); fi
  done
  [ "$v" != f16 ] && rm -f "$model"
  rm -rf $W/gguf/off
done
wait
upload "$OUT/logs/f16.sha256" $TAG/logs/f16.sha256
upload "$OUT/logs/convert.log" $TAG/logs/convert.log
log "=== DONE"
