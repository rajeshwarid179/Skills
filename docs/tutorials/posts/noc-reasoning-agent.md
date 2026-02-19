
# Teaching a Model to Reason Over Telecom Network Incidents

This tutorial walks you through a complete pipeline for fine-tuning a reasoning model that can autonomously diagnose and resolve telecom network incidents. Using [Nemo-Skills](../../index.md) together with a [NoC Reasoning Agent](https://github.com/aiden200/NoC_Reasoning_Agent){target="_blank"}, we will take [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B){target="_blank"} and teach it to perform step-by-step root-cause analysis with tool-calling — the same workflow a human NOC (Network Operations Center) engineer follows today.

If you're following along, you'll need access to an NVIDIA DGX box (or equivalent) with eight NVIDIA A100 (or newer) GPUs, or a Slurm cluster with similarly configured nodes. The full pipeline — from data processing through training to evaluation — takes several hours depending on dataset size and hardware.

<!-- more -->

## Background

In traditional telco operations, network incidents begin with alarms from network elements (eNodeBs, gNodeBs, routers, transmission links). NOC engineers manually validate each alarm by checking FM dashboards, PM KPIs, topology views, logs, and customer-impact tools. They then perform root-cause analysis and either apply a fix (restarts, reroutes, configuration corrections) or escalate to field teams.

A fine-tuned reasoning model automates this entire flow:

1. **Multi-source validation** — Checks multiple OSS/BSS sources via tool calls
2. **Step-by-step RCA** — Performs root-cause analysis methodically
3. **Automated healing** — Triggers healing scripts automatically
4. **Pattern recognition** — Uses historical data patterns to filter out self-recovering alarms

The result is dramatic reduction in Mean Time to Resolve (MTTR) and operational cost, moving toward a zero-touch, self-healing network.

## Setup

To orchestrate the pipeline jobs, Nemo-Skills uses Docker containers. You'll need to install [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html){target="_blank"} if running locally or use a Slurm cluster that supports [NVIDIA/pyxis](https://github.com/NVIDIA/pyxis){target="_blank"}.

!!! important "Before you begin"
    All commands in this tutorial must be run from the **root of a cloned Nemo-Skills repository** (the directory that contains `recipes/`, `nemo_skills/`, and `mkdocs.yml`). The NoC recipe lives at `recipes/noc-reasoning-agent/` and is used as-is — no copying of recipe files is required. When jobs run in the container, recipe paths are available under `/nemo_run/code/recipes/noc-reasoning-agent/` (see [code packaging](../../basics/code-packaging.md)). To use custom prompts or configs, see the [prompt format](../../basics/prompt-format.md) documentation.

### Step 1: Install the package

From the repository root:

```bash
pip install -e .
```

### Step 2: Run ns setup (required for generation, training, and evaluation)

You **must** run `ns setup` once and complete the interactive prompts. This creates a cluster config file (e.g. `cluster_configs/local.yaml`) that `ns generate`, `ns run_cmd`, and `ns nemo_rl` use. If you skip this step, those commands will fail with **"Cluster config local not found"**.

```bash
ns setup
```

When asked:

1. **Where to store cluster configs?** — Accept the default (`./cluster_configs`) or choose another directory.
2. **What type of config?** — Choose **local** (for running on your machine with Docker).
3. **Config name?** — Use **local** (default) so that `--cluster=local` in the tutorial commands works.
4. **What mounts would you like to add?** — Enter your **Nemo-Skills repository root** path mapped to `/workspace`. For example, if your clone is at `/home/nvidia/Skills`, enter: `/home/nvidia/Skills:/workspace`. You can add more mounts comma-separated (e.g. for models) if needed.
5. **Set HF_HOME** — Enter a path inside your mounts to avoid re-downloading models, e.g. `/workspace/.cache/huggingface` (when your repo root is mounted as `/workspace`). Leave empty to skip (some jobs may then require `--skip_hf_home_check`).
6. **Other environment variables?** — Optional; leave empty or add as needed.
7. **Pull Docker containers now?** — Yes is recommended so everything is ready for the first job.

After `ns setup` finishes, you can run the Data Processing steps below (they do not need the cluster config). For **Synthetic Data Generation**, **Model Training**, and **Evaluation**, the cluster config is required.

For more details and troubleshooting, see the [Nemo-Skills cluster configs](../../basics/cluster-configs.md) documentation.

All scripts and prompts referenced in this tutorial are available in the [recipes/noc-reasoning-agent](https://github.com/NVIDIA-NeMo/Skills/tree/main/recipes/noc-reasoning-agent){target="_blank"} directory of the Nemo-Skills repository. To confirm the recipe is present and runnable from your clone:

```bash
python recipes/noc-reasoning-agent/scripts/filtering/match_keywords.py --help
```

In the following sections, we always use `--cluster=local`. Change to `--cluster=slurm` (or whatever you named the config) if running on a Slurm cluster. When using Slurm, commands will finish immediately and schedule jobs in the cluster queue.

Disable the uncommitted-changes check that can interfere with development workflows:

```bash
export NEMO_SKILLS_DISABLE_UNCOMMITTED_CHANGES_CHECK=1
```

The recipe includes a sample dataset at `recipes/noc-reasoning-agent/data/synthetic_incidents.csv`. Pipeline outputs go to `recipes/noc-reasoning-agent/data/` and `recipes/noc-reasoning-agent/outputs/` (scripts create these dirs as needed).

## Data Processing

The pipeline starts with raw incident CSV data. We progressively filter it to keep only actionable, remotely-solvable incidents that are most useful for training.

### Classify Incidents

Categorize incidents by solution type (Soft Solve, Physical Intervention, Unknown). Run from the **Nemo-Skills repository root**:

```bash
python recipes/noc-reasoning-agent/scripts/filtering/match_keywords.py \
    --input_csv recipes/noc-reasoning-agent/data/synthetic_incidents.csv \
    --output_csv recipes/noc-reasoning-agent/data/categorized_incidents.csv
```

### Filter the Dataset

Apply a series of filters to narrow the dataset to high-quality, actionable incidents:

```bash
# Remove auto-recovered incidents
python recipes/noc-reasoning-agent/scripts/filtering/filter_rows.py \
    --input_csv recipes/noc-reasoning-agent/data/categorized_incidents.csv \
    --output_csv recipes/noc-reasoning-agent/data/filtered_file.csv \
    --filter_type auto

# Keep only remotely-solvable incidents
python recipes/noc-reasoning-agent/scripts/filtering/filter_rows.py \
    --input_csv recipes/noc-reasoning-agent/data/filtered_file.csv \
    --output_csv recipes/noc-reasoning-agent/data/filtered_file.csv \
    --filter_type soft_solve

# Keep top 16 fault categories
python recipes/noc-reasoning-agent/scripts/filtering/filter_rows.py \
    --input_csv recipes/noc-reasoning-agent/data/filtered_file.csv \
    --output_csv recipes/noc-reasoning-agent/data/filtered_file.csv \
    --filter_type problem_codes

# Keep top 10 resolution methods
python recipes/noc-reasoning-agent/scripts/filtering/filter_rows.py \
    --input_csv recipes/noc-reasoning-agent/data/filtered_file.csv \
    --output_csv recipes/noc-reasoning-agent/data/finalized_dataset.csv \
    --filter_type close_codes
```

### Convert to JSONL

Convert the filtered CSV into the JSONL format required by Nemo-Skills:

```bash
python recipes/noc-reasoning-agent/scripts/utils/create_input_jsonl_from_incidents.py \
    --input recipes/noc-reasoning-agent/data/finalized_dataset.csv \
    --output recipes/noc-reasoning-agent/outputs/input_incident.jsonl \
    --examples_by_problem_code 1000
```

The `--examples_by_problem_code 1000` flag limits to 1000 examples per fault category for a balanced training set.

## Synthetic Data Generation

With the input data prepared, we use a powerful teacher model to generate structured reasoning traces. This is a two-phase process: first we generate structured resolution procedures, then we inject detailed reasoning into each step.

### Phase 1: Generate Structured Procedures

Use the teacher model ([gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b){target="_blank"}) to generate step-by-step incident resolution procedures:

```bash
ns generate \
    --cluster=local \
    --server_type=vllm \
    --expname=gpt-oss-sdg-with-python \
    --model=openai/gpt-oss-120b \
    --server_gpus=8 \
    --output_dir=/workspace/recipes/noc-reasoning-agent/outputs/sdg/ \
    --input_file=/workspace/recipes/noc-reasoning-agent/outputs/input_incident.jsonl \
    ++prompt_config=/nemo_run/code/recipes/noc-reasoning-agent/prompts/formatting_prompt.yaml \
    ++inference.tokens_to_generate=8192 \
    ++inference.temperature=0.6 \
    ++chat_template_kwargs.reasoning_effort=medium \
    ++inference.endpoint_type=text \
    ++code_execution=false \
    ++server.enable_soft_fail=True \
    ++skip_filled=False --rerun_done
```

The `ns generate` command starts a vLLM server, sends each incident through the prompt template in `formatting_prompt.yaml`, and writes the results to `/workspace/recipes/noc-reasoning-agent/outputs/sdg/output.jsonl`. For more details about the generation pipeline, see the [generation](../../pipelines/generation.md) documentation.

### Parse and Format Steps

Extract structured resolution steps from the raw model output:

```bash
python recipes/noc-reasoning-agent/scripts/utils/format_reasoning_json.py \
    --input recipes/noc-reasoning-agent/outputs/sdg/output.jsonl \
    --output recipes/noc-reasoning-agent/outputs/sdg/formatted_output.json \
    --jsonl_file recipes/noc-reasoning-agent/outputs/input_incident.jsonl \
    --parse_type steps_extraction
```

### Phase 2: Inject Reasoning Traces

Run the teacher model again to add detailed thinking traces to each procedural step:

```bash
ns generate \
    --cluster=local \
    --server_type=vllm \
    --expname=gpt-oss-sdg-with-python \
    --model=openai/gpt-oss-120b \
    --server_gpus=8 \
    --output_dir=/workspace/recipes/noc-reasoning-agent/outputs/sdg_reason/ \
    --input_file=/workspace/recipes/noc-reasoning-agent/outputs/sdg/formatted_output.json \
    ++prompt_config=/nemo_run/code/recipes/noc-reasoning-agent/prompts/shortened_prompt_reasoning.yaml \
    ++inference.tokens_to_generate=8192 \
    ++inference.temperature=0.6 \
    ++chat_template_kwargs.reasoning_effort=medium \
    ++inference.endpoint_type=text \
    ++code_execution=false \
    ++skip_filled=False --rerun_done \
    ++server.enable_soft_fail=True
```

### Compile Training Data

Merge the structured procedures with reasoning traces into a model-ingestable format:

```bash
python recipes/noc-reasoning-agent/scripts/utils/format_reasoning_json.py \
    --input recipes/noc-reasoning-agent/outputs/sdg/output.jsonl \
    --output_dir recipes/noc-reasoning-agent/outputs/sdg/full_data \
    --jsonl_file recipes/noc-reasoning-agent/outputs/input_incident.jsonl \
    --reasoning_jsonl recipes/noc-reasoning-agent/outputs/sdg_reason/output.jsonl \
    --parse_type compile_reasoning
```

This step tokenizes content for the target model, compresses reasoning steps, and organizes data into a curriculum based on reasoning complexity.

## Model Training

With synthetic data generated, we fine-tune the model using [NeMo-RL](https://github.com/NVIDIA-NeMo/RL/){target="_blank"} with the Megatron backend.

### Prepare SFT Data

First, split the data into training and testing sets:

```bash
python recipes/noc-reasoning-agent/scripts/utils/split_incident_data.py \
    --input_dir recipes/noc-reasoning-agent/outputs/sdg/full_data \
    --train_output recipes/noc-reasoning-agent/outputs/training_data_split.jsonl \
    --test_output recipes/noc-reasoning-agent/outputs/testing_data_split.jsonl
```

Then prepare the data in the format required for supervised fine-tuning:

```bash
ns run_cmd \
    --log_dir=/workspace/recipes/noc-reasoning-agent/logs/prepare-sft-data-incidence \
    --expname=prep-sft-data-inci \
    --run_after=gpt-oss-sdg-with-python \
    --cluster=local \
    'python -m nemo_skills.training.prepare_data \
        --config-path /nemo_run/code/recipes/noc-reasoning-agent/configs \
        --config-name noc_reasoning_sft \
        input_files=/workspace/recipes/noc-reasoning-agent/outputs/training_data_split.jsonl \
        output_path=/workspace/recipes/noc-reasoning-agent/outputs/sft-data-incidence.jsonl \
        prompt_config=/nemo_run/code/recipes/noc-reasoning-agent/prompts/prompt_incident.yaml \
        tokenizer=Qwen/Qwen3-32B \
        filters.remove_contaminated=false \
        add_unlabeled=true \
        filters.trim_solutions=false'
```

The prompt template in `prompt_incident.yaml` defines the NOC engineer system prompt and the 11 available tool definitions (Check_Alarm_Status, Check_Element_Health, Execute_Remote_Action, etc.) that the model will learn to call during reasoning.

### Run SFT Training

Fine-tune [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B){target="_blank"} using NeMo-RL with the Megatron backend:

```bash
ns nemo_rl sft \
    --cluster=local \
    --expname=training \
    --output_dir=/workspace/recipes/noc-reasoning-agent/training \
    --hf_model=Qwen/Qwen3-32B \
    --num_nodes=1 \
    --num_gpus=8 \
    --training_data=/workspace/recipes/noc-reasoning-agent/outputs/sft-data-incidence.jsonl \
    --backend=megatron \
    --final_hf_path=/workspace/recipes/noc-reasoning-agent/training/qwen3-32b-improved-hf \
    ++sft.max_num_epochs=1 \
    ++policy.megatron_cfg.tensor_model_parallel_size=8 \
    ++policy.megatron_cfg.activation_checkpointing=True \
    ++policy.megatron_cfg.sequence_parallel=True \
    ++policy.model_name=Qwen/Qwen3-32B \
    ++policy.max_total_sequence_length=16384 \
    ++policy.train_global_batch_size=32 \
    ++policy.optimizer.kwargs.lr=1e-5 \
    ++checkpointing.save_weights_only=true \
    ++checkpointing.keep_top_k=1 \
    ++policy.lr=1e-5
```

Key training parameters:

- `tensor_model_parallel_size=8` splits the model across all 8 GPUs
- `activation_checkpointing=True` reduces memory usage by recomputing activations
- `max_total_sequence_length=16384` sets the context length for reasoning traces
- `lr=1e-5` is a conservative learning rate appropriate for fine-tuning

To learn more about SFT configuration, see the [Nemo-Skills training](../../pipelines/training.md) documentation.

## Evaluation

To evaluate the fine-tuned model, we use a ReAct (Reasoning + Acting) agent that calls NOC tools at each step, then compare its incident resolution accuracy against the baseline model.

### Prepare Test Data

Prepare the test set in the same format as training:

```bash
ns run_cmd \
    --log_dir=/workspace/recipes/noc-reasoning-agent/logs/prepare-test-data-incidence \
    --expname=prep-test-data-inci \
    --run_after=gpt-oss-sdg-with-python \
    --cluster=local \
    'python -m nemo_skills.training.prepare_data \
        --config-path /nemo_run/code/recipes/noc-reasoning-agent/configs \
        --config-name noc_reasoning_sft \
        input_files=/workspace/recipes/noc-reasoning-agent/outputs/testing_data_split.jsonl \
        output_path=/workspace/recipes/noc-reasoning-agent/outputs/sft-test-incidence.jsonl \
        prompt_config=/nemo_run/code/recipes/noc-reasoning-agent/prompts/prompt_incident.yaml \
        tokenizer=Qwen/Qwen3-32B \
        filters.remove_contaminated=false \
        add_unlabeled=true \
        filters.trim_solutions=false'
```

### Build Agent Input

Create the ReAct agent input file containing incident prompts with tool response data:

```bash
python recipes/noc-reasoning-agent/scripts/ns_pipelines/prepare_react_agent.py \
    recipes/noc-reasoning-agent/outputs/testing_data_split.jsonl \
    recipes/noc-reasoning-agent/outputs/sft-test-incidence.jsonl \
    --output recipes/noc-reasoning-agent/outputs/final_agent_input.jsonl \
    --prompt_config recipes/noc-reasoning-agent/prompts/prompt_incident.yaml
```

### Install Agent Dependencies

Install the additional libraries needed for the ReAct agent:

```bash
pip install --upgrade langgraph langchain langchain-huggingface transformers torch accelerate pandas
```

### Run the Fine-Tuned Agent

No `PYTHONPATH` is needed: run from the repository root as below. The recipe scripts resolve their imports automatically.

```bash
python recipes/noc-reasoning-agent/scripts/create_agent_with_tools_batch.py \
    --input recipes/noc-reasoning-agent/outputs/final_agent_input.jsonl \
    --output recipes/noc-reasoning-agent/outputs/agent_responses.jsonl \
    --weights_dir recipes/noc-reasoning-agent/training/qwen3-32b-improved-hf
```

### Run the Baseline Agent

For comparison, run the same evaluation using the original (non-fine-tuned) model:

```bash
python recipes/noc-reasoning-agent/scripts/create_agent_with_tools_batch.py \
    --input recipes/noc-reasoning-agent/outputs/final_agent_input.jsonl \
    --output recipes/noc-reasoning-agent/outputs/baseline_agent_responses.jsonl \
    --weights_dir Qwen/Qwen3-32B
```

### Compare Results

Evaluate both models by computing close-code accuracy (how often the model selects the correct resolution method):

```bash
# Fine-tuned model
python recipes/noc-reasoning-agent/scripts/evaluation/problem_code_evaluation.py recipes/noc-reasoning-agent/outputs/agent_responses.jsonl

# Baseline model
python recipes/noc-reasoning-agent/scripts/evaluation/problem_code_evaluation.py recipes/noc-reasoning-agent/outputs/baseline_agent_responses.jsonl
```

The evaluation script matches the model's predicted close code against the expected answer using synonym-aware matching (e.g. "Resolved" and "Issue Corrected" are both recognized). You should see a meaningful improvement in the fine-tuned model's accuracy compared to the baseline.

## What's next?

With Nemo-Skills, you can easily extend this pipeline in several directions:

- **Scale the dataset** — Generate more synthetic incidents or add new fault categories to broaden coverage.
- **Add more tools** — Extend the tool set beyond the 11 NOC tools to cover additional operational workflows.
- **Multi-turn reasoning** — Experiment with longer reasoning chains by increasing `tokens_to_generate` and `max_total_sequence_length`.
- **Deploy with vLLM** — Serve the fine-tuned model using the [start-server pipeline](../../pipelines/start-server.md) for production inference.

All the commands used in this tutorial can be combined into a single Python script using the Nemo-Skills [Python API](../../pipelines/index.md#python-interface), enabling end-to-end reproducibility. With just one line change (`--cluster=slurm`), you can transition from local prototyping to large-scale experiments on a Slurm cluster.

This pipeline demonstrates that the same synthetic-data-generation and fine-tuning approach that works for math reasoning can be applied to real-world industrial domains like telecom network operations — teaching models not just to think, but to act.
