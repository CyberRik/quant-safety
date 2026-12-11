"""Phase 8 generation: phase3/run_gguf.py unchanged, with the phase-8 prompt sets swapped in.
Same arguments as phase3/run_gguf.py."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "phase3"))
import prompts8  # noqa: E402
import run_gguf  # noqa: E402

run_gguf.build_prompt_sets = prompts8.build_prompt_sets

if __name__ == "__main__":
    run_gguf.main()
