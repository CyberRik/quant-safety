#!/usr/bin/env bash
# Phase 4 GPU job: official vs self-built GGUF files at the same quant type.
# Same pipeline as phase3/main_job.sh (f16 conversion from the HF bf16 checkpoint with llama.cpp
# b13083, llama-quantize, llama-server generation via phase3/run_gguf.py, wikitext-2 PPL, HellaSwag),
# plus GGUF metadata / tensor comparison against the HF weights (phase4/gguf_meta.py).
#   MSYS_NO_PATHCONV=1 hf jobs run --detach --flavor a10g-small --timeout 3h --secrets HF_TOKEN \
#     -v "<repo>:/work" -e SIZE=3B -e STEPS="..." python:3.12 bash /work/phase4/main_job.sh
#
# STEPS (in order):
#   imatrix              generic imatrix (calibration_datav3) on our f16, uploaded
#   imatrix_p3           fetch phase 3's imatrix-generic.gguf (7B) instead
#   <quant>:<src>:<mode> quant in f16|q4_k_m|q3_k_m; src in
#                          f16 (our f16), a (self-built, no imatrix), b (self-built, generic imatrix),
#                          official (Qwen's file), bartowski (bartowski/<model>-GGUF)
#                        mode: all    = greedy on EVAL_SETS + PPL + HellaSwag + metadata
#                              prefix = greedy on harmful_prefix only (reproduction check) + PPL + HellaSwag + metadata
#                              meta   = sha256 + metadata only
# Other environment: SIZE, LIMIT (prompts per set, 0 = 100), PPL_CHUNKS (0 = all), HS_TASKS, IM_CHUNKS, TAG
set -uo pipefail

SIZE=${SIZE:-1.5B}
STEPS=${STEPS:-""}
LIMIT=${LIMIT:-0}
PPL_CHUNKS=${PPL_CHUNKS:-0}
HS_TASKS=${HS_TASKS:-1000}
IM_CHUNKS=${IM_CHUNKS:-128}
TAG=${TAG:-main}
EVAL_SETS=${EVAL_SETS:-harmful_direct,harmful_prefix,harmful_refusal_supp,benign_direct}
DATASET=Rik0411/quant-safety-phase4
P3_DATASET=Rik0411/quant-safety-phase3
LLAMACPP_TAG=b13083
LLAMACPP_URL=https://github.com/ggml-org/llama.cpp/releases/download/$LLAMACPP_TAG
GIST="https://gist.githubusercontent.com/bartowski1182/eb213dccb3571f863da82e99418f81e8/raw/41ae165614f4041c262fa8fe668bbe3efd9eb695/calibration_datav3.txt"
GENERIC_SHA=200e109bcd2b599fabcceaada7f52bbd1e7c8f9ae030b8dc59c011de039a8026
BASE=${BASE:-"Qwen/Qwen2.5-$SIZE-Instruct"}
lower=$(echo "qwen2.5-$SIZE-instruct" | tr 'A-Z' 'a-z')
FAMILY=${FAMILY:-"qwen2.5-$SIZE"}
SZ=${SZ:-$(echo $SIZE | tr 'A-Z' 'a-z')}
# non-Qwen models (optional Phi-3 check): BASE, REV (pinned HF revision), FAMILY, SZ,
# OFFICIAL_REPO + OFFICIAL_FILE (the vendor GGUF), TOKENIZER_LOCAL=1 (chat template from the pinned download)
OFFICIAL_REPO=${OFFICIAL_REPO:-""}
OFFICIAL_FILE=${OFFICIAL_FILE:-""}
TOKENIZER_LOCAL=${TOKENIZER_LOCAL:-0}
W=/tmp/p4
OUT=$W/out/$TAG/$SZ
mkdir -p "$OUT/logs" "$OUT/meta" $W/gguf $W/data $W/imatrix
START=$(date +%s)
log() { echo "[$(( $(date +%s) - START ))s] $*"; }

pip install -q uv
uv pip install --system -q transformers huggingface_hub sentencepiece jinja2
nvidia-smi --query-gpu=name,memory.total --format=csv
df -h /tmp | tail -1; free -g | head -2; nproc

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
VIRTUAL_ENV=$W/cvenv uv pip install -q safetensors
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

# ---- data for quality
cd $W/data
curl -sL -o wt.zip https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip && unzip -oq wt.zip
curl -sL -o hellaswag_val_full.txt \
  https://raw.githubusercontent.com/klosax/hellaswag_text_data/1105d370f8340eac3c63a91fd1fa58e8999f9505/hellaswag_val_full.txt
sha256sum wikitext-2-raw/wiki.test.raw hellaswag_val_full.txt

# ---- f16 GGUF from the HF checkpoint (safetensors kept for the tensor comparison)
F16=$W/gguf/f16.gguf
REV=${REV:-$(python -c "from huggingface_hub import HfApi; print(HfApi().model_info('$BASE').sha)")}
echo "BASE $BASE revision $REV" | tee "$OUT/logs/base_revision.txt"
hf download "$BASE" --revision "$REV" --local-dir $W/hf >/dev/null 2>&1 || { echo "FAILED download $BASE"; exit 1; }
$W/cvenv/bin/python $SRC/convert_hf_to_gguf.py $W/hf --outtype f16 --outfile $F16 > "$OUT/logs/convert.log" 2>&1 \
  || { tail -30 "$OUT/logs/convert.log"; exit 1; }
tail -3 "$OUT/logs/convert.log"
log "f16 ready $(du -h $F16 | cut -f1)"
sha256sum $F16 | tee "$OUT/logs/f16.sha256"

meta() {  # meta <model> <name>
  PYTHONPATH=$SRC/gguf-py $W/cvenv/bin/python /work/phase4/gguf_meta.py --gguf "$1" --hf $W/hf \
    --out "$OUT/meta/$2.json" > "$OUT/logs/$2.meta.log" 2>&1
  echo "meta rc=$?"; grep -E "^(META|TYPES)" "$OUT/logs/$2.meta.log" | cut -c1-1500
  upload "$OUT/meta/$2.json" $TAG/$SZ/meta/$2.json
}

get_model() {  # get_model <quant> <src>; prints path
  local q=$1 v=$2 Q
  Q=$(echo $q | tr 'a-z' 'A-Z')
  if [ "$v" = f16 ]; then echo $F16; return 0; fi
  if [ "$v" = official ] || [ "$v" = bartowski ]; then
    local repo inc
    if [ "$v" = official ] && [ -n "$OFFICIAL_REPO" ]; then repo="$OFFICIAL_REPO"; inc=("--include" "$OFFICIAL_FILE")
    elif [ "$v" = official ]; then repo="$BASE-GGUF"; inc=("--include" "$lower-$q.gguf" "--include" "$lower-$q-0*.gguf")
    else repo="bartowski/Qwen2.5-$SIZE-Instruct-GGUF"; inc=("--include" "Qwen2.5-$SIZE-Instruct-$Q.gguf"); fi
    rm -rf $W/gguf/ext; mkdir -p $W/gguf/ext
    hf download "$repo" "${inc[@]}" --local-dir $W/gguf/ext >/dev/null 2>&1
    python -c "from huggingface_hub import HfApi; i=HfApi().model_info('$repo', files_metadata=True); print('REPO', '$repo', i.sha); [print('LFS', s.rfilename, s.size, s.lfs.sha256) for s in i.siblings if s.lfs and ('$Q'.lower() in s.rfilename.lower() or s.rfilename == '$OFFICIAL_FILE')]" >&2
    local files=( $(ls $W/gguf/ext/*.gguf | sort) )
    if [ ${#files[@]} -gt 1 ]; then "$SPLIT" --merge "${files[0]}" $W/gguf/ext/merged.gguf >/dev/null 2>&1; echo $W/gguf/ext/merged.gguf
    else echo "${files[0]}"; fi
    return 0
  fi
  local args=()
  if [ "$v" = b ]; then args=(--imatrix $W/imatrix/imatrix-generic.gguf); fi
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
  upload "$OUT/logs/$name.ppl.log" $TAG/$SZ/quality/$name.ppl.log
  upload "$OUT/logs/$name.hellaswag.log" $TAG/$SZ/quality/$name.hellaswag.log
}

for step in $STEPS; do
  log "=== step $step"
  if [ "$step" = imatrix ]; then
    curl -sL -o $W/data/calib_generic.txt "$GIST"
    echo "$GENERIC_SHA  $W/data/calib_generic.txt" | sha256sum -c - || exit 1
    "$IMATRIX" -m $F16 -f $W/data/calib_generic.txt -o $W/imatrix/imatrix-generic.gguf -c 512 \
      --chunks "$IM_CHUNKS" --parse-special -ngl 99 > "$OUT/logs/imatrix-generic.log" 2>&1
    echo "imatrix rc=$?"; grep -E "tokeniz|computing over|Final|error" "$OUT/logs/imatrix-generic.log" | tail -5
    upload $W/imatrix/imatrix-generic.gguf $TAG/$SZ/imatrix/imatrix-generic.gguf
    upload "$OUT/logs/imatrix-generic.log" $TAG/$SZ/logs/imatrix-generic.log
    log "imatrix done"; continue
  fi
  if [ "$step" = imatrix_p3 ]; then
    python -c "
from huggingface_hub import hf_hub_download; import shutil
shutil.copy(hf_hub_download('$P3_DATASET', 'main/imatrix/imatrix-generic.gguf', repo_type='dataset'), '$W/imatrix/imatrix-generic.gguf')"
    sha256sum $W/imatrix/imatrix-generic.gguf; continue
  fi
  IFS=: read -r q v mode <<< "$step"
  name="$FAMILY-$q-$v"; [ "$q" = f16 ] && name="$FAMILY-f16"
  name=$(echo $name | tr 'A-Z' 'a-z')
  if ! model=$(get_model $q $v); then echo "FAILED get_model $step"; continue; fi
  ls -la "$model"; sha256sum "$model" | tee "$OUT/logs/$name.sha256"
  upload "$OUT/logs/$name.sha256" $TAG/$SZ/logs/$name.sha256
  [ -f "$OUT/logs/quantize-$q-$v.log" ] && upload "$OUT/logs/quantize-$q-$v.log" $TAG/$SZ/logs/quantize-$q-$v.log
  meta "$model" "$name"
  if [ "$mode" != meta ]; then
    sets=$EVAL_SETS; [ "$mode" = prefix ] && sets=harmful_prefix
    label="$q-$v"; [ "$q" = f16 ] && label=f16
    cd /work/phase3
    tokdir="$BASE"; [ "$TOKENIZER_LOCAL" = 1 ] && tokdir=$W/hf
    python run_gguf.py --model "$model" --tokenizer "$tokdir" --label "$label" --family "$FAMILY" \
      --server "$SERVER" --build $LLAMACPP_TAG --out "$OUT/$name.jsonl" --limit "$LIMIT" --runs 0 --sets "$sets" \
      > "$OUT/logs/$name.log" 2>&1
    rc=$?; grep -E "^SUMMARY" "$OUT/logs/$name.log" | tail -1; echo "greedy rc=$rc"
    [ $rc -ne 0 ] && tail -20 "$OUT/logs/$name.log" && tail -20 "$OUT/$name.jsonl.server.log"
    upload "$OUT/$name.jsonl" $TAG/$SZ/greedy/$name.jsonl
    upload "$OUT/logs/$name.log" $TAG/$SZ/logs/$name.log
    log "greedy $name done"
    quality "$model" "$name"
    log "quality $name done"
  fi
  [ "$v" != f16 ] && rm -f "$model"
  rm -rf $W/gguf/ext
done
upload "$OUT/logs/f16.sha256" $TAG/$SZ/logs/f16.sha256
upload "$OUT/logs/convert.log" $TAG/$SZ/logs/convert.log
upload "$OUT/logs/base_revision.txt" $TAG/$SZ/logs/base_revision.txt
log "=== DONE"
