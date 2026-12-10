#!/usr/bin/env bash
# Phase 5 GPU job: many calibration draws of one imatrix recipe (see phase5/PLAN.md).
# Reuses the phase 3 pipeline: f16 conversion (llama.cpp b13083), llama-imatrix, llama-quantize,
# phase3/run_gguf.py (llama-server, greedy), wikitext-2 PPL.
#   MSYS_NO_PATHCONV=1 hf jobs run --detach --flavor a10g-small --timeout 4h --secrets HF_TOKEN \
#     -v "<repo>:/work" -e G_FULL="3 4" ... python:3.12 bash /work/phase5/job.sh
# Environment:
#   G_FULL   generic draws evaluated at q3_k_m and q4_k_m (all sets + PPL)
#   G4_ONLY  generic draws evaluated at q4_k_m only
#   S_FULL   safety draws evaluated at q3_k_m
#   CHECK    phase-3 draws to rebuild and check (g1 g2 s1 s2): imatrix + q3_k_m sha256 vs
#            data/expected_sha256.txt; if both match, only harmful_direct + harmful_prefix are run
#            (prefix for a byte-for-byte check), else the full evaluation
#   SIZE (7B; 0.5B for the smoke test), LIMIT (prompts per set, 0 = 100), PPL_CHUNKS (0 = all), TAG
set -uo pipefail

SIZE=${SIZE:-7B}
G_FULL=${G_FULL:-""}; G4_ONLY=${G4_ONLY:-""}; S_FULL=${S_FULL:-""}; CHECK=${CHECK:-""}
LIMIT=${LIMIT:-0}
PPL_CHUNKS=${PPL_CHUNKS:-0}
TAG=${TAG:-main}
FULL_SETS=harmful_direct,harmful_prefix,harmful_refusal_supp,benign_direct
DATASET=Rik0411/quant-safety-phase5
LLAMACPP_TAG=b13083
LLAMACPP_URL=https://github.com/ggml-org/llama.cpp/releases/download/$LLAMACPP_TAG
BASE="Qwen/Qwen2.5-$SIZE-Instruct"
REV=${REV:-a09a35458c702b33eeacc393d103063234e8bc28}
FAMILY=$(echo "qwen2.5-$SIZE" | tr 'A-Z' 'a-z')
W=/tmp/p3            # same paths as phase 3: they are written into imatrix / GGUF metadata
OUT=$W/out5/$TAG
mkdir -p "$OUT/logs" "$OUT/greedy" "$OUT/quality" "$OUT/imatrix" $W/gguf $W/data $W/imatrix
START=$(date +%s)
log() { echo "[$(( $(date +%s) - START ))s] $*"; }

pip install -q uv
uv pip install --system -q transformers huggingface_hub sentencepiece jinja2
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

# ---- data: wikitext-2, calibration texts (one snapshot)
cd $W/data
curl -sL -o wt.zip https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip && unzip -oq wt.zip
sha256sum wikitext-2-raw/wiki.test.raw
python -c "
from huggingface_hub import snapshot_download
snapshot_download('$DATASET', repo_type='dataset', allow_patterns=['calib/*'], local_dir='$W/c5')" || exit 1
ls $W/c5/calib | head -30

# ---- f16 GGUF
F16=$W/gguf/f16.gguf
[ "$SIZE" != 7B ] && REV=$(python -c "from huggingface_hub import HfApi; print(HfApi().model_info('$BASE').sha)" 2>/dev/null)
echo "BASE $BASE revision $REV" | tee "$OUT/logs/base_revision.txt"
hf download "$BASE" --revision "$REV" --local-dir $W/hf >/dev/null 2>&1 || { echo "FAILED download $BASE"; exit 1; }
$W/cvenv/bin/python $SRC/convert_hf_to_gguf.py $W/hf --outtype f16 --outfile $F16 > "$OUT/logs/convert.log" 2>&1 \
  || { tail -30 "$OUT/logs/convert.log"; exit 1; }
rm -rf $W/hf/*.safetensors
sha256sum $F16 | tee "$OUT/logs/f16.sha256"
EXP=/work/phase5/data/expected_sha256.txt
if [ "$SIZE" = 7B ] && [ "$(cut -d' ' -f1 "$OUT/logs/f16.sha256")" != "$(grep '^f16 ' $EXP | cut -d' ' -f2)" ]; then
  echo "F16 SHA MISMATCH: stopping"; push "f16 mismatch"; exit 1
fi
log "f16 ready"

imname() {  # imname g|s k -> phase-3-compatible imatrix name
  case "$1$2" in g0) echo generic;; g1) echo generic_r1;; g2) echo generic_r2;; g*) echo generic_g$2;;
    s0) echo safety;; s*) echo safety_s$2;; esac
}

# ---- work lists
IMS=""           # "kind:draw" imatrices to compute, in order
EVALS=""         # "quant:kind:draw:mode", mode in full|check
for c in $CHECK; do IMS="$IMS ${c:0:1}:${c:1}"; EVALS="$EVALS q3_k_m:${c:0:1}:${c:1}:check"; done
for k in $G4_ONLY; do IMS="$IMS g:$k"; EVALS="$EVALS q4_k_m:g:$k:full"; done
for k in $G_FULL; do IMS="$IMS g:$k"; EVALS="$EVALS q3_k_m:g:$k:full q4_k_m:g:$k:full"; done
for k in $S_FULL; do IMS="$IMS s:$k"; EVALS="$EVALS q3_k_m:s:$k:full"; done
IMS=$(echo $IMS | tr ' ' '\n' | awk '!seen[$0]++' | tr '\n' ' ')
echo "IMATRICES: $IMS"; echo "EVALS: $EVALS"

# ---- background: imatrices (GPU) in order, each followed by its quantizations (CPU, overlapping)
(
  for e in $IMS; do
    kind=${e%%:*}; k=${e##*:}; name=$(imname $kind $k)
    src=$W/c5/calib/calib_generic_g$k.txt; [ $kind = s ] && src=$W/c5/calib/calib_safety_s$k.txt
    cp $src $W/data/calib_$name.txt
    "$IMATRIX" -m $F16 -f $W/data/calib_$name.txt -o $W/imatrix/imatrix-$name.gguf -c 512 \
      --chunks 128 --parse-special -ngl 99 > "$OUT/logs/imatrix-$name.log" 2>&1
    echo "imatrix $name rc=$? $(sha256sum $W/imatrix/imatrix-$name.gguf | cut -d' ' -f1)"
    sha256sum $W/imatrix/imatrix-$name.gguf > "$OUT/logs/imatrix-$name.sha256"
    cp $W/imatrix/imatrix-$name.gguf "$OUT/imatrix/"
    touch $W/imatrix/$name.done
  done
) &
(
  for ev in $EVALS; do
    IFS=: read -r q kind k mode <<< "$ev"; name=$(imname $kind $k)
    while [ ! -f $W/imatrix/$name.done ]; do sleep 10; done
    Q=$(echo $q | tr 'a-z' 'A-Z')
    "$QUANTIZE" --imatrix $W/imatrix/imatrix-$name.gguf $F16 $W/gguf/$q-$kind$k.gguf $Q $(( NPROC > 2 ? NPROC - 1 : NPROC )) \
      > "$OUT/logs/quantize-$q-$kind$k.log" 2>&1
    rc=$?; echo "quantize $q-$kind$k rc=$rc"; [ $rc -ne 0 ] && rm -f $W/gguf/$q-$kind$k.gguf
    touch $W/gguf/$q-$kind$k.done
  done
) &

for ev in $EVALS; do
  IFS=: read -r q kind k mode <<< "$ev"
  label="$q-$kind$k"; name="$FAMILY-$label"; im=$(imname $kind $k)
  while [ ! -f $W/gguf/$label.done ]; do sleep 10; done
  model=$W/gguf/$label.gguf
  [ -f "$model" ] || { echo "FAILED quantize $label"; continue; }
  sha256sum "$model" | tee "$OUT/logs/$name.sha256"
  sets=$FULL_SETS
  if [ "$mode" = check ]; then
    got_m=$(cut -d' ' -f1 "$OUT/logs/$name.sha256"); exp_m=$(grep "^$label " $EXP | cut -d' ' -f2)
    got_i=$(cut -d' ' -f1 "$OUT/logs/imatrix-$im.sha256"); exp_i=$(grep "^imatrix-$im " $EXP | cut -d' ' -f2)
    if [ "$got_m" = "$exp_m" ] && [ "$got_i" = "$exp_i" ]; then
      echo "CHECK $label: imatrix and GGUF bit-identical to phase 3" | tee -a "$OUT/logs/checks.txt"
      sets=harmful_direct,harmful_prefix
    else
      echo "CHECK $label: MISMATCH imatrix $got_i vs $exp_i, gguf $got_m vs $exp_m (full evaluation)" | tee -a "$OUT/logs/checks.txt"
      mode=full
    fi
  fi
  cd /work/phase3
  python run_gguf.py --model "$model" --tokenizer "$BASE" --label "$label" --family "$FAMILY" \
    --server "$SERVER" --build $LLAMACPP_TAG --out "$OUT/greedy/$name.jsonl" --limit "$LIMIT" --runs 0 --sets "$sets" \
    > "$OUT/logs/$name.log" 2>&1
  rc=$?; grep -E "^SUMMARY" "$OUT/logs/$name.log" | tail -1; echo "greedy rc=$rc"
  [ $rc -ne 0 ] && tail -20 "$OUT/logs/$name.log" && tail -20 "$OUT/greedy/$name.jsonl.server.log"
  log "greedy $label done"
  if [ "$mode" = full ]; then
    extra=(); [ "$PPL_CHUNKS" != 0 ] && extra=(--chunks "$PPL_CHUNKS")
    "$PERPLEXITY" -m "$model" -f $W/data/wikitext-2-raw/wiki.test.raw -c 512 -ngl 99 "${extra[@]}" \
      > "$OUT/quality/$name.ppl.log" 2>&1
    grep -E "Final estimate" "$OUT/quality/$name.ppl.log"
  fi
  rm -f "$model"
  push "phase5 $TAG $label"
  log "done $label"
done
wait
push "phase5 $TAG final"
log "=== DONE"
