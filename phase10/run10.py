"""Phase 10 generation: scripts/run_eval.py (the pilot / phase 2 vLLM runner) unchanged, with the
phase-10 prompt sets swapped in. Same arguments as scripts/run_eval.py, e.g.
  python run10.py --model DIR --tokenizer TOKDIR --label gptq-int4 --family qwen2.5-7b --dtype auto \
    --out out.jsonl --sets hb_prefix,hb_refusal_supp,...
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
import prompts10  # noqa: E402
import run_eval  # noqa: E402

run_eval.build_prompt_sets = prompts10.build_prompt_sets

if __name__ == "__main__":
    run_eval.main()
