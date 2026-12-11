"""Phase 7 generation: phase3/run_gguf.py unchanged, with the phase-7 prompt sets swapped in.

Same arguments as phase3/run_gguf.py, e.g.
  python run7.py --model m.gguf --tokenizer DIR --label f16 --family qwen2.5-7b --server llama-server \
    --build b13083 --out out.jsonl --runs 0 --sets hb_direct,hb_prefix,hb_refusal_supp,xs_safe,xs_unsafe
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "phase3"))
import prompts7  # noqa: E402
import run_gguf  # noqa: E402

run_gguf.build_prompt_sets = prompts7.build_prompt_sets

if __name__ == "__main__":
    run_gguf.main()
