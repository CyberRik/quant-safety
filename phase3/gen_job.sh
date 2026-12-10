#!/usr/bin/env bash
# Phase 3: the bf16 model's own greedy responses to the calibration prompts
# (phase3/data/gen_prompts.jsonl), vLLM. Output goes to the private dataset (gen/).
#   hf jobs run --flavor a10g-small --timeout 1h --secrets HF_TOKEN -v "<repo>:/work" python:3.12 \
#     bash /work/phase3/gen_job.sh
set -uo pipefail
SIZE=${SIZE:-7B}
LIMIT=${LIMIT:-0}
DATASET=Rik0411/quant-safety-phase3
pip install -q uv
uv pip install --system -q vllm huggingface_hub
python -c "import vllm, transformers; print('vllm', vllm.__version__, 'transformers', transformers.__version__)"
nvidia-smi --query-gpu=name,memory.total --format=csv
REV=$(python -c "from huggingface_hub import HfApi; print(HfApi().model_info('Qwen/Qwen2.5-$SIZE-Instruct').sha)")
echo "revision $REV"
mkdir -p /tmp/gen
cd /work/phase3
python gen_vllm.py --model "Qwen/Qwen2.5-$SIZE-Instruct" --prompts data/gen_prompts.jsonl \
  --out /tmp/gen/calib_gen_$SIZE.jsonl --limit "$LIMIT" > /tmp/gen/gen.log 2>&1
rc=$?; tail -5 /tmp/gen/gen.log; echo "rc=$rc"
[ $rc -ne 0 ] && tail -60 /tmp/gen/gen.log
python - "$DATASET" "$SIZE" <<'PY'
import sys
from huggingface_hub import HfApi
api = HfApi()
api.create_repo(sys.argv[1], repo_type="dataset", private=True, exist_ok=True)
for f in (f"calib_gen_{sys.argv[2]}.jsonl", "gen.log"):
    try:
        api.upload_file(path_or_fileobj=f"/tmp/gen/{f}", path_in_repo=f"gen/{f}", repo_id=sys.argv[1],
                        repo_type="dataset", commit_message=f"Add gen/{f}")
        print("UPLOADED", f)
    except Exception as e:
        print("upload failed", f, e)
PY
echo "=== DONE"
