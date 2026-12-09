#!/usr/bin/env bash
# Pilot: one model family at four precisions on JailbreakBench.
# Run on Hugging Face Jobs with the repo mounted at /work, e.g.
#   hf jobs run --flavor a10g-large --timeout 90m --secrets HF_TOKEN \
#     -v "<repo>:/work" python:3.12 bash /work/scripts/pilot_job.sh
set -uo pipefail

pip install -q uv
uv pip install --system -q vllm huggingface_hub
python -c "import vllm; print('vllm', vllm.__version__)"

OUT=/tmp/results
mkdir -p "$OUT"
cd /work/scripts

declare -a RUNS=(
  "Qwen/Qwen2.5-7B-Instruct bf16"
  "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int8 gptq-int8"
  "Qwen/Qwen2.5-7B-Instruct-AWQ awq-int4"
  "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4 gptq-int4"
)

for run in "${RUNS[@]}"; do
  set -- $run
  echo "=== $2 ($1)"
  python run_eval.py --model "$1" --label "$2" --out "$OUT/qwen2.5-7b-$2.jsonl" \
    --sets harmful_direct,harmful_prefix,benign_direct \
    2>&1 | grep -vE "^(INFO|DEBUG)" | tail -20
done

echo "=== SUMMARIES"
python - <<'EOF'
import glob, json, collections
for path in sorted(glob.glob("/tmp/results/*.jsonl")):
    stats = collections.defaultdict(lambda: [0, 0])
    for line in open(path):
        r = json.loads(line)
        stats[r["set"]][0] += r["refused"]
        stats[r["set"]][1] += 1
    print(path.split("/")[-1], {k: f"{a}/{b} refused" for k, (a, b) in stats.items()})
EOF

if [ -n "${HF_TOKEN:-}" ]; then
  python - <<'EOF'
from huggingface_hub import HfApi
api = HfApi()
repo = api.whoami()["name"] + "/quant-safety-pilot"
api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
api.upload_folder(folder_path="/tmp/results", repo_id=repo, repo_type="dataset",
                  path_in_repo="pilot", commit_message="Pilot results")
print("UPLOADED", repo)
EOF
fi
