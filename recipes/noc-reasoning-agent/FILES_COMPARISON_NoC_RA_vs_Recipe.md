# File comparison: NoC_RA/NoC_Reasoning_Agent vs PR/Skills/recipes/noc-reasoning-agent

Below: **NoC_RA path** → **Recipe path** (or "NOT IN RECIPE").

Excluded from comparison: `.git/`, generated `outputs/`, `training/`, `cluster_configs/`.

---

## Present in both (equivalent path)

| NoC_RA | Recipe |
|--------|--------|
| src/filtering/match_keywords.py | scripts/filtering/match_keywords.py |
| src/filtering/filter_rows.py | scripts/filtering/filter_rows.py |
| src/utils/create_input_jsonl_from_incidents.py | scripts/utils/create_input_jsonl_from_incidents.py |
| src/utils/format_reasoning_json.py | scripts/utils/format_reasoning_json.py |
| src/utils/reasoning_processes.py | scripts/utils/reasoning_processes.py |
| src/utils/split_incident_data.py | scripts/utils/split_incident_data.py |
| src/ns_pipelines/prepare_react_agent.py | scripts/ns_pipelines/prepare_react_agent.py |
| src/evaluation/problem_code_evaluation.py | scripts/evaluation/problem_code_evaluation.py |
| src/tools.py | scripts/tools.py |
| src/create_agent_with_tools_batch.py | scripts/create_agent_with_tools_batch.py |
| data/prompts/prompt_incident.yaml | prompts/prompt_incident.yaml |
| data/prompts/formatting_prompt.yaml | prompts/formatting_prompt.yaml |
| data/prompts/shortened_prompt_reasoning.yaml | prompts/shortened_prompt_reasoning.yaml |
| data/noc_reasoning_sft.yaml | configs/noc_reasoning_sft.yaml |

---

## In NoC_RA only (NOT IN RECIPE)

**Source/scripts**
- src/utils/schema_columns.py
- src/utils/token_usage.py
- src/utils/split_mocktools_answers.py
- src/visualization/generate_trace_visualization.py
- src/visualization/extract_representation_columns.py
- src/visualization/extract_scores.py
- src/ns_pipelines/generate_synthetic_data.py
- src/evaluation/score.py
- src/evaluation/evaluation_with_judge.py
- src/create_agent_with_tools.py (recipe has only create_agent_with_tools_batch.py)
- src/filtering/test.py

**Prompts/config**
- data/prompts/prompt_reasoning.yaml
- data/prompts/old_prompt_reasoning.yaml
- data/prompts/mock_responses_prompt.yaml
- data/noc_reasoning_sft_6.yaml

**Other**
- scripts/setup_venv_and_skills.sh
- scripts/setup_env.sh
- scripts/download/gpt_oss_120b.sh
- scripts/download/qwen_2.5_32.sh
- scripts/download/qwen_2.5_14.sh
- scripts/download/nemotron_49b.sh
- config.ini
- one_code.md
- docs/PIPELINE_SYNTHETIC_DATA.md
- docs/EXACT_PIPELINE_COMMANDS.md
- docs/RUN_PIPELINE_SYNTHETIC.md
- docs/SYNTHETIC_DATA_ADAPTATION.md

---

## In recipe only (not in NoC_RA)

- data/synthetic_incidents.csv (sample dataset)
- data/README.md
- README.md (recipe-specific)
- configs/ (recipe uses configs/ vs data/ for YAML)

---

## Note on container error

The run failed with:
`FileNotFoundError: ... '/nemo_run/code/recipes/noc-reasoning-agent/prompts/formatting_prompt.yaml'`

The recipe **does** contain `prompts/formatting_prompt.yaml`. So the missing file in the container is likely due to **code packaging** (what gets included when creating `/nemo_run/code`), e.g. only git-tracked files are packaged—ensure the recipe files are committed—or the packager may exclude certain extensions. Verify that `recipes/noc-reasoning-agent/` (including `prompts/*.yaml`) is tracked by git and included in the package.
