# SWE-bench Local Agent Runner (Ollama/OpenAI)

This project wires a local/remote LLM agent into the official SWE-bench evaluation harness and provides a fast, reproducible workflow to:
- Generate patch predictions for SWE-bench instances
- Clean/normalize model output into valid unified diffs
- Evaluate those predictions inside Dockerized testbeds
- Iterate quickly on a single instance before scaling up

## Repository layout

- `my_agent.py`
  - LLM agent entry used by the generator.
  - Supports both local Ollama (e.g., Qwen) and OpenAI (e.g., `gpt-4o`) via environment variables.
  - Prompt enforces “unified diff only” (no markdown fences/prose).

- `generate_predictions_with_agent.py`
  - Reads a SWE-bench dataset and calls `my_agent.solve_task` to produce predictions JSONL.
  - Cleans patches via `extract_diff` and `extract_minimal_patch` to improve `git apply` success.
  - Anchored two-pass: if a diff is produced, fetches the exact file at `repo@base_commit` and requests a diff relative to that content (reduces hunk mismatch).
  - Flags:
    - `--instance_ids`: generate for a specific instance or small set
    - `--max_instances`: limit how many to generate
    - `--parallel_workers`: parallelize generation (set to 1 to minimize API calls)

- `SWE-bench/` (upstream)
  - Official harness and datasets code (installed in editable mode).
  - Evaluation CLI: `python -m swebench.harness.run_evaluation`.

- `logs/` (created at runtime)
  - Build and evaluation logs per run/instance; useful for debugging patch apply and tests.

- `results/*.jsonl`
  - Model predictions consumed by the harness.

## Prerequisites

- macOS with Docker Desktop running (M-series supported; images build locally)
- Conda environment with Python 3.11+
- Adequate disk space for Docker images

## Setup

```bash
# 1) Create/activate your env
source ~/miniconda3/etc/profile.d/conda.sh
conda create -n swe-bench python=3.11 -y
conda activate swe-bench

# 2) Install SWE-bench
python -m pip install -e ./SWE-bench

# 3) LLM client(s)
# Local Ollama (optional)
python -m pip install -U langchain-ollama
# OpenAI (optional)
python -m pip install -U langchain-openai
```

## Configure the LLM

Create a `.env` or export env vars.

- Local Ollama (example Qwen):
```
MODEL_NAME="qwen2.5-coder:7b"
API_BASE="http://localhost:11434"
```

- OpenAI (example GPT-4o):
```
MODEL_NAME="openai/gpt-4o"
API_BASE="https://api.openai.com/v1"
OPENAI_API_KEY="sk-..."
```

Notes:
- `my_agent.py` detects `openai/*` and uses `langchain-openai`.
- For Ollama, pull the model and ensure the server is running.

## Minimal single-instance loop (fast iteration, low cost)

1) Generate one prediction:
```bash
MODEL_NAME="openai/gpt-4o" API_BASE="https://api.openai.com/v1" \
python ./generate_predictions_with_agent.py \
  --dataset_name princeton-nlp/SWE-bench_Lite \
  --split test \
  --max_instances 1 \
  --instance_ids psf__requests-1963 \
  --output_path ./results/openai-gpt4o__SWE-bench_Lite__test.jsonl \
  --model_name openai-gpt4o \
  --parallel_workers 1
```

2) Evaluate that instance (ARM Macs: use `--namespace ''`):
```bash
python -m swebench.harness.run_evaluation \
  --dataset_name princeton-nlp/SWE-bench_Lite \
  --split test \
  --predictions_path ./results/openai-gpt4o__SWE-bench_Lite__test.jsonl \
  --instance_ids psf__requests-1963 \
  --max_workers 1 \
  --timeout 300 \
  --run_id openai-gpt4o-single \
  --namespace ''
```

3) Inspect results:
- Summary: `openai-gpt4o.openai-gpt4o-single.json`
- Instance logs: `logs/run_evaluation/openai-gpt4o-single/<model>/<instance_id>/`

If the patch fails to apply, the anchored two-pass in the generator aligns context to `repo@base_commit`. If tests fail, the patch compiles/applies but isn’t correct yet—iterate the prompt/logic or try a stronger model.

## Scaling up (after one instance succeeds)

- Generate more predictions (light parallel):
```bash
MODEL_NAME="openai/gpt-4o" API_BASE="https://api.openai.com/v1" \
python ./generate_predictions_with_agent.py \
  --dataset_name princeton-nlp/SWE-bench_Lite \
  --split test \
  --max_instances 10 \
  --output_path ./results/openai-gpt4o__SWE-bench_Lite__test.jsonl \
  --model_name openai-gpt4o \
  --parallel_workers 2
```

- Evaluate with a couple workers (watch CPU/disk):
```bash
python -m swebench.harness.run_evaluation \
  --dataset_name princeton-nlp/SWE-bench_Lite \
  --split test \
  --predictions_path ./results/openai-gpt4o__SWE-bench_Lite__test.jsonl \
  --max_workers 2 \
  --timeout 900 \
  --run_id openai-gpt4o-10 \
  --namespace ''
```

## Lifecycle summary

1) Select dataset/instances → `generate_predictions_with_agent.py`  
2) Agent → LLM call(s)
   - Pass 1: diff from issue text
   - Pass 2: anchored diff using exact file content from `repo@base_commit` (only if pass 1 produced a diff)
3) Patch cleaning → JSONL predictions
4) Harness builds container(s), applies patch, runs tests
5) Reports (JSON) & logs per instance

## Keeping API usage and costs low

- Use `--instance_ids` and `--max_instances 1` while iterating on a single task.
- Set `--parallel_workers 1` to avoid concurrent API calls.
- Keep `--timeout 300` on single-instance evals to fail fast.
- The generator’s two-pass anchored step only triggers a second API call if a diff was produced on pass 1. To guarantee one call per instance, temporarily comment the anchored-pass block in `generate_predictions_with_agent.py` (search for “anchored pass”) or add a flag to disable it.

## Notes for Apple Silicon (ARM64)

- Always add `--namespace ''` to evaluation runs so images build locally for ARM.
- Ensure Docker Desktop has sufficient CPU and disk.

## Troubleshooting

- Patch won’t apply:
  - Check `logs/run_evaluation/<run_id>/<model>/<instance_id>/run_instance.log`
  - Ensure headers use `--- a/<path>` and `+++ b/<path>`, and the paths are repo-correct
- Tests fail after applying:
  - Inspect the same log and `report.json` for failing tests; refine the patch logic
- Docker build errors:
  - Re-run with `--force_rebuild true` and check `logs/build_images/...`

## License

This integrates the MIT-licensed SWE-bench repository; local changes here are intended for research/benchmarking use.