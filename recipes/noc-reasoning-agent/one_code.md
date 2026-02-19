# Overview:
Mission: To create and release a fine-tuning playbook that integrates synthetic data generation, training, and evaluation pipelines, showcasing a reasoning model’s ability to autonomously perform NoC Engineer workflows. Collaborate with TechM using real incident data to ensure realistic trace generation and validate operational accuracy. Leverage TechM as a multiplier to expand our knowledge ecosystem, enabling them to adopt and scale this process across multiple telecom customers.

# How this project is targeting to transform the existing processes at Telco:
AI-driven reasoning models with tool-calling will transform telco network operation centers by replacing today’s highly manual, alarm-driven workflows. In traditional telcos, incidents begin with alarms from network elements (eNodeBs, gNodeBs, routers, transmission links) hitting the fault management system. NOC engineers then validate the alarm by checking multiple systems—FM dashboards, PM KPIs, topology views, logs, and customer-impact tools—before performing root-cause analysis and either applying a fix (restarts, reroutes, configuration corrections) or escalating to field teams. Many of these alarms auto-clear, but engineers still spend time triaging them. A reasoning model automates this entire flow: it checks multiple OSS/BSS sources via tool calls, performs RCA step-by-step, triggers healing scripts, and—using patterns learned from historical data—filters out alarms that consistently self-recover so engineers only focus on real issues.
This leads to a dramatic improvement in efficiency, MTTR (mean time to resolve), and operational quality. Instead of hours spent swiveling between systems, the AI can diagnose and resolve incidents in seconds, correlate multi-vendor data, document actions, and trigger workflows without human intervention. Events such as cell outages, transmission flaps, hardware degradation, congestion spikes, and configuration mismatches can be autonomously detected, validated, and remediated. In other words, NOC will shift from firefighting thousands of alarms a day to supervising an intelligent automation layer that handles the bulk of routine incidents, allowing engineers to concentrate on complex failures, network design, and long-term optimization. The end state is a zero-touch, self-healing network with far lower Opex and significantly improved customer experience.

# Installation and Setup Guide

This installation guide is following the instructions to enhance a Math Model found in https://nvidia.github.io/NeMo-Skills/tutorials/2025/07/10/a-simple-pipeline-to-improve-math-reasoning-accuracy/ but modifies the steps to train Qwen32B with NOC Data for Telco


(Optional) Create conda environment:
```
conda create -n noc_agent python==3.11
conda activate noc_agent
```

Run: `export NEMO_SKILLS_DISABLE_UNCOMMITTED_CHANGES_CHECK=1` to disable commit checking



## Setup

1. Clone this GitHub and execute the following script in python to convert the csv file to the required jsonl format required by NeMo Skills.

   ``` 
    gitlab clone https://github.com/aiden200/NoC_Reasoning_Agent.git
    cd NoC_Reasoning_agent
    mkdir outputs
   ```

2. Install NeMoSkills. The first command installs the GitHub and the second sets up your environment. 

   ```
   git clone https://github.com/NVIDIA-NeMo/Skills.git
   cd Skills
   pip install -e .
   cd ..
   ```

   ```
   ns setup
   ```
    *Note:* During the ns setup, when you see the prompt `What mounts would you like to add? (comma separated)`, this is asking you to specify the local directories you want to mount into the cluster environment so they are accessible during runs. When prompted to set `HF_HOME`, set it as: `~/.cache/huggingface`. If you run into any issues, check the [documentation](https://nvidia-nemo.github.io/Skills/basics/cluster-configs/) for setting up the config file.

   <details>
    <summary> Common issues </summary>

    Problem: `ModuleNotFoundError: No module named 'nemo_run'`
    Solution: Run `which ns` to make sure the path is pointing to your local conda environment, not the global enviornment. 

    Solution: `export PATH="/home/nvidia/miniconda3/envs/noc_agent/bin:$PATH"`

## Data Processing
1. Classify if an incident can be solved remotely ("Soft Solve"), requires physical intervention from a human ("Physical Intervention"), or in an unkown category. 

    ```
    python src/filtering/match_keywords.py \
        --input_csv data/anonymized-Incidents_Last_6_Months.csv \
        --output_csv data/categorized_incidents.csv
    ```

2. Filter rows that either
    - Have "Auto Recovered" in the close_code column
    - Or have "Event Cleared with No Action Taken" in the close_notes.

    ```
    python src/filtering/filter_rows.py \
        --input_csv data/categorized_incidents.csv \
        --output_csv data/filtered_file.csv \
        --filter_type auto
    ```
    
    This should leave around ~70k rows. 

3. Filter rows that do not have "Soft Solve" as their solution.

    ```
    python src/filtering/filter_rows.py \
        --input_csv data/filtered_file.csv \
        --output_csv data/filtered_file.csv \
        --filter_type soft_solve
    ```

    This should leave around ~40k rows.

4. Filter rows that only contain the top 16 problem codes.

    ```
    python src/filtering/filter_rows.py \
        --input_csv data/filtered_file.csv \
        --output_csv data/filtered_file.csv \
        --filter_type problem_codes
    ```

    This should leave around ~28k rows.

5. Filter rows that only contain the top 10 close codes.

    ```
    python src/filtering/filter_rows.py \
        --input_csv data/filtered_file.csv \
        --output_csv data/finalized_dataset.csv \
        --filter_type close_codes
    ```

    This leaves around ~20k rows.


## Generating Synthetic Data


1.  Prepare the Synthetic Data. 
    
    ```bash
    python -m src.utils.create_input_jsonl_from_incidents \
        --input data/finalized_dataset.csv \
        --output outputs/input_incident.jsonl \
        --examples_by_problem_code 1000
    ```
   
    Optionally, set a limit on the number of rows using the `--limit [NUMBER]` flag. 

    <!-- Optionally, if you would like to specify which incidents to reason about, you can specify them in a required_incidents file [Example](#data/required_incidents.txt). Add `--required_incidents [FILE PATH]` as an additional argument.  -->

2. (Optional) Review the prompt configuration. 

    ``` 
    more data/formatting_prompt.yaml
    ```

    TODO: UPdate the iteration Prompt
    TODO: Fix the close_code 

<!-- 3. Please obtain the appropriate data files and populate the `data` directory. The `data` directory should look like this:
    ```
    data
    ├── finalized_dataset.csv
    ├── mock_responses_prompt.yaml
    └── prompt_incident.yaml
    ``` -->


3. Based on the [standardized steps](src/utils/reasoning_processes.py) per problem code, our teacher model determines if we followed these setps.

    Command for running GPT-oss:
    ``` bash
    ns generate  \
    --cluster=local \
    --server_type=vllm  \
    --expname=gpt-oss-sdg-with-python \
    --model=openai/gpt-oss-120b \
    --server_gpus=8  \
    --output_dir=/workspace/outputs/sdg/ \
    --input_file=/workspace/outputs/input_incident.jsonl \
    ++prompt_config=/workspace/data/prompts/formatting_prompt.yaml \
    ++inference.tokens_to_generate=8192 \
    ++inference.temperature=0.6 \
    ++chat_template_kwargs.reasoning_effort=medium \
    ++inference.endpoint_type=text \
    ++code_execution=false \
    ++skip_filled=False --rerun_done
    ```

4. Parse the json output and prepare the data for the next step. The next steps will be to inject reasoning traces into each step.
    <!-- Parsing tools -->

    ``` bash
    python src/utils/format_reasoning_json.py \
        --input outputs/sdg/output.jsonl \
        --output outputs/sdg/formatted_output.json \
        --jsonl_file outputs/input_incident.jsonl \
        --parse_type steps_extraction
    ```


5. Given the structured procedure, we now inject thinking traces to each step. 
<!-- Our reasoning effort is set to "low" so that we can reason about all 10 steps. -->
<!-- Injecting "thinking" process -->
    
    ``` bash
    ns generate  \
    --cluster=local \
    --server_type=vllm  \
    --expname=gpt-oss-sdg-with-python \
    --model=openai/gpt-oss-120b \
    --server_gpus=8  \
    --output_dir=/workspace/outputs/sdg_reason/ \
    --input_file=/workspace/outputs/sdg/formatted_output.json \
    ++prompt_config=/workspace/data/prompts/prompt_reasoning.yaml \
    ++inference.tokens_to_generate=8192 \
    ++inference.temperature=0.6 \
    ++chat_template_kwargs.reasoning_effort=medium \
    ++inference.endpoint_type=text \
    ++code_execution=false \
    ++skip_filled=False --rerun_done \
    ++server.enable_soft_fail=True 
    ```

    TODO: Iterate the reasoning traces. 

6. Convert the traces into a model-ingestable format compatible with NeMo-RL and Qwen. This includes tokenizing the content, compressing / squashing the reasoning steps, and injecting multi-step reasoning tokens for Qwen. We then organize the data into a [curriculum based](#https://medium.com/aiguys/curriculum-learning-83b1b2221f33) on the number of reasoning steps required per example.

    ``` bash
    python src/utils/format_reasoning_json.py \
        --input outputs/sdg/output.jsonl \
        --output_dir outputs/sdg/full_data \
        --jsonl_file outputs/input_incident.jsonl \
        --reasoning_jsonl outputs/sdg_reason/output.jsonl \
        --parse_type compile_reasoning
    ```

    This is the way Qwen 3 [calls its tools](#https://ollama.com/library/qwen3:32b/blobs/ae370d884f10). This is an example of how Qwen's prompt template works.

    ```
    <|im_start|>system
    You are Qwen. Answer the user. Use tools when helpful.

    # Tools

    You may call one or more functions to assist with the user query.

    You are provided with function signatures within <tools></tools> XML tags:
    <tools>
    {"type": "function", "function": {"name": "get_current_weather", "description": "Get current weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
    </tools>

    For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
    <tool_call>
    {"name": <function-name>, "arguments": <args-json-object>}
    </tool_call>
    <|im_end|>
    <|im_start|>user
    What’s the weather in San Jose right now? /think
    <|im_end|>
    <|im_start|>assistant
    <tool_call>
    {"name":"get_current_weather","arguments":{"city":"San Jose"}}
    </tool_call><|im_end|>
    <|im_start|>user
    <tool_response>
    {"city":"San Jose","temperature_f":68,"conditions":"Partly cloudy"}
    </tool_response><|im_end|>
    <|im_start|>assistant
    <think>[internal reasoning omitted]</think>
    It’s partly cloudy and about 68°F in San Jose right now.
    ```

<!-- 7. 
    #TODO
    (Optional) If you would like to see in depth of the traces generated, we provide a visualization option:

    ``` bash
    python3 src/visualization/generate_trace_visualization.py outputs/sdg/output.jsonl incident_report.html [(Optional)Number of traces to show] [(Optional) filter category]
    ```
    
    Example that will show 15 traces filtered by the RAN category:

    ``` bash
    python3 src/visualization/generate_trace_visualization.py outputs/sdg/output.jsonl incident_report.html 75
    ```

    The results should be generated as a html file under `incident_report.html`.
 -->


7. We need to prepare our input and outputs for SFT. We first split our data:

    ```
    python -m src.utils.split_incident_data \
        --input_dir outputs/sdg/full_data \
        --train_output outputs/training_data_split.jsonl \
        --test_output outputs/testing_data_split.jsonl
    ```
    Run the tokenizer:

    ```
    ns run_cmd --log_dir=/workspace/prepare-sft-data-indicence --expname=prep-sft-data-inci --run_after=solution-generation --cluster=local \
        'python -m nemo_skills.training.prepare_data \
            --config-path /workspace/data \
            --config-name noc_reasoning_sft \
            input_files=/workspace/outputs/training_data_split.jsonl \
            output_path=/workspace/outputs/sft-data-incidence.jsonl \
            prompt_config=/workspace/data/prompts/prompt_incident.yaml \
            tokenizer=Qwen/Qwen3-32B \
            filters.remove_contaminated=false \
            add_unlabeled=true \
            filters.trim_solutions=false'
    ```

    <!-- If using Nemotron, replace tokenizer with `tokenizer=nvidia/Llama-3_3-Nemotron-Super-49B-v1` -->



## Generating our new Telco reasoning model.
1. Run SFT with the synthetic data.

<!-- ```
ns nemo_rl sft \
    --cluster=local \
    --expname=training \
    --output_dir=/workspace/training \
    --hf_model=Qwen/Qwen3-32B \
    --num_nodes=1 \
    --num_gpus=8 \
    --training_data=/workspace/outputs/sft-data-incidence.jsonl \
    --backend=fsdp \
    --final_hf_path=/workspace/training/qwen2.5-32b-improved-hf \
    --disable_wandb \
    ++policy.megatron_cfg.enabled=False \
    ++sft.max_num_epochs=4 \
    ++policy.dtensor_config.enabled=True \
    ++policy.model_name=Qwen/Qwen3-32B \
    ++policy.tensor_model_parallel_size=8 \
    ++policy.dtensor_cfg.tensor_parallel_size=8 \
    ++policy.max_total_sequence_length=8192 \
    ++policy.train_global_batch_size=32 \
    ++policy.optimizer.kwargs.lr=1e-5 \
    ++policy.dtensor_cfg.sequence_parallel=true  
``` -->
    ```
    ns nemo_rl sft \
        --cluster=local \
        --expname=training \
        --output_dir=/workspace/training \
        --hf_model=Qwen/Qwen3-32B\
        --num_nodes=1 \
        --num_gpus=8 \
        --training_data=/workspace/outputs/sft-data-incidence.jsonl \
        --backend=megatron \
        --final_hf_path=/workspace/training/qwen3-32b-improved-hf \
        --disable_wandb \
        ++sft.max_num_epochs=1 \
        ++policy.megatron_cfg.tensor_model_parallel_size=8 \
        ++policy.megatron_cfg.activation_checkpointing=True \
        ++policy.megatron_cfg.sequence_parallel=True \
        ++policy.model_name=Qwen/Qwen3-32B\
        ++policy.max_total_sequence_length=8192 \
        ++policy.train_global_batch_size=32 \
        ++policy.optimizer.kwargs.lr=1e-5 \
        ++checkpointing.save_weights_only=true \
        ++checkpointing.keep_top_k=1 \
        ++policy.lr=1e-5

    ```

<!-- ```
ns nemo_rl sft \
    --cluster=local \
    --expname=training \
    --output_dir=/workspace/training \
    --hf_model=nvidia/Llama-3_3-Nemotron-Super-49B-v1 \
    --num_nodes=1 \
    --num_gpus=8 \
    --training_data=/workspace/outputs/sft-data-incidence-Nemotron.jsonl \
    --backend=fsdp \
    --final_hf_path=/workspace/training/qwen2.5-32b-improved-hf \
    --disable_wandb \
    ++policy.dtensor_cfg._v2=true \
    ++policy.model_name=nvidia/Llama-3_3-Nemotron-Super-49B-v1 \
    ++sft.max_num_epochs=1 \
    ++policy.dynamic_batching.enabled=false \
    ++policy.sequence_packing.enabled=false \
    ++policy.dtensor_cfg.tensor_parallel_size=1 \
    ++policy.dtensor_cfg.context_parallel_size=8 \
    ++policy.optimizer.kwargs.lr=1e-5 \
    ++policy.make_sequence_length_divisible_by=16

``` -->


2. Prepare the test data:
    ```
    ns run_cmd --log_dir=/workspace/prepare-test-data-indicence --expname=prep-test-data-inci --run_after=solution-generation --cluster=local \
        'python -m nemo_skills.training.prepare_data \
            --config-path /workspace/data \
            --config-name noc_reasoning_sft \
            input_files=/workspace/outputs/testing_data_split.jsonl \
            output_path=/workspace/outputs/sft-test-incidence.jsonl \
            prompt_config=/workspace/data/prompts/prompt_incident.yaml \
            tokenizer=Qwen/Qwen3-32B \
            filters.remove_contaminated=false \
            add_unlabeled=true \
            filters.trim_solutions=false'
    ```


2. Preare the file that will be digested by the react agent. This file will contain the Question with all the details in the columns that can be found in the data used for training incident_sft_data.jsonl  along with the responses for the tools that can be found in the file output from step 8 final_testing_output.jsonl

    Run the script in the following way

    ```
    python src/ns_pipelines/prepare_react_agent.py \
     outputs/testing_data_split.jsonl \
     outputs/sft-test-incidence.jsonl \
     --output outputs/final_agent_input.jsonl\
     --prompt_config data/prompts/prompt_incident.yaml
    ```


3. Create the React Agent 
    Set up your new sft trained model for inference. Please review [`src/create_agent_with_tools.py`](src/create_agent_with_tools.py).

    ```
    # Requirements
    pip install --upgrade langgraph langchain langchain-huggingface transformers torch accelerate pandas
    ```

3. Invoke the react agent with the generated jsonl file. This will go line by line creating the questions and invoking the right tools with the preconfigured answer. 

    Run the fine-tuned model:
    ```
    python src/create_agent_with_tools_batch.py --input outputs/final_agent_input.jsonl --output outputs/agent_responses.jsonl --gpu 1 --limit 100
    ```

    Run the baseline model:
    ```
    python src/create_agent_with_tools_batch.py --input outputs/final_agent_input.jsonl --output outputs/baseline_agent_responses.jsonl --weights_dir Qwen/Qwen3-32B --limit 500
    ```

4. Evaluate base and trained model
    Create an LLM as a Judge pipeline. We will use gpt oss - 120B as a Judge to evaluate the pipeline. Spin up a NIM following these [instructions](https://build.nvidia.com/openai/gpt-oss-120b/deploy).

5. Create a  python file to run the evaluation pipeline. Create the following file:

    ```
    # Requirements:
    pip install --upgrade pandas requests langchain-nvidia-ai-endpoints rouge-score bert-score torch
    ```
    Then run the script with the agent results: 

    Eval fine-tuned model:
    ```
    python src/evaluation/evaluation_with_judge.py outputs/agent_responses.jsonl --nim_url=http://localhost:8000/v1 --model=openai/gpt-oss-120b --output_file evaluations.jsonl
    ```

    Eval baseline model:
    ```
    python src/evaluation/evaluation_with_judge.py outputs/baseline_agent_responses.jsonl --nim_url=http://localhost:8000/v1 --model=openai/gpt-oss-120b --output_file baseline_evaluations.jsonl
    ```

6. See the results:

    ```
    python src/evaluation/score.py evaluations.jsonl
    ```
    
    Baseline model:
    ```
    python src/evaluation/score.py baseline_evaluations.jsonl
    ```




