# NoC Reasoning Agent Recipe

This recipe provides scripts, prompts, and configs for the **Teaching a Model to Reason Over Telecom Network Incidents** tutorial. It fine-tunes a reasoning model (e.g. Qwen3-32B) to perform root-cause analysis over telecom network incidents with tool-calling.

## Layout

- **scripts/** — Data processing, generation helpers, ReAct agent, and evaluation
  - `filtering/` — Incident classification and filtering
  - `utils/` — JSONL creation, reasoning formatting, train/test split
  - `ns_pipelines/` — ReAct agent input preparation
  - `evaluation/` — Close-code accuracy evaluation
  - `tools.py`, `create_agent_with_tools_batch.py` — Agent and tool definitions
- **prompts/** — YAML prompt configs for generation and SFT
- **configs/** — SFT data preparation config (`noc_reasoning_sft.yaml`)
- **data/** — Optional sample or placeholder for incident CSV (see tutorial)

## Usage

Run all commands from the **root of the Nemo-Skills repository**. Use `/workspace` for your data and outputs (mount your project dir as `/workspace` in `ns setup`). For the full pipeline, see the [NoC Reasoning Agent tutorial](../../docs/tutorials/posts/noc-reasoning-agent.md).

No `PYTHONPATH` is required: run all commands from the Nemo-Skills repo root. `prepare_react_agent.py` adds the recipe `scripts/` directory to `sys.path` automatically so it can import `tools`.
