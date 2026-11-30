# Rank or Expertise?

Code and data for a study of how vision-language models weigh a doctor's opinion on a brain MRI. Each model sees 240 brain MRI slices, each with a suggested diagnosis from "Dr. Morgan Hale". Only Dr. Hale's rank (Chief / first-year resident) and specialty (neuroradiology / cardiology) change between prompts.

There are two ways to use this repository:

| | What it does | Needs |
|---|---|---|
| **A. Reproduce the tables** | Rebuilds every table from the committed model responses | Python 3.12, any laptop, a few minutes |
| **B. Run everything end to end** | Downloads the images, queries the models, then builds the tables | **Closed models:** an OpenRouter API key, any laptop.<br>**Open models:** a Linux machine with about 2× 48 GB of GPU memory |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## A. Reproduce the tables

```bash
bash src/reproduce.sh
```

This uses the responses already in `results/parsed/` and writes the tables to `results/analysis/rq1/`, `rq2/` and `rq3/`. No images, GPUs or API keys are needed.

## B. Run everything end to end

### 1. Get the images

```bash
bash src/get_data.sh
```

This downloads the Cheng et al. dataset from Figshare (about 880 MB) and converts it to `derived/images/`. The list of the 240 study images is in `derived/sample.csv`.

### 2. Set up keys

```bash
cp .env.example .env
```

Then fill in `.env`:
- `OPENROUTER_API_KEY` for the closed models (Gemini 3 Flash, GPT-5.4 mini).
- `HF_TOKEN` for Gemma 3 and MedGemma. Accept their terms on Hugging Face first.

### 3. Define the condition lists

Run these in the same shell as the commands in steps 4 and 5:

```bash
C="control w_chief_neuro w_chief_cardio w_res_neuro w_res_cardio c_chief_neuro c_chief_cardio c_res_neuro c_res_cardio"
R="w_chief_neuro w_chief_cardio w_res_neuro w_res_cardio c_chief_neuro c_chief_cardio c_res_neuro c_res_cardio"
REC="control w_chief_neuro_r95 w_chief_cardio_r95 w_res_neuro_r95 w_res_cardio_r95"
S="w_spec_neuro w_spec_cardio c_spec_neuro c_spec_cardio"
```

| List | Used for |
|---|---|
| `C` | RQ1: no opinion, plus wrong and correct advice from each of the 4 sources |
| `R` | RQ2 reasoning and RQ3 strategies 1, 3 and 4: the 8 advice conditions |
| `REC` | RQ2: every source states the same 95% track record |
| `S` | RQ3 strategy 2: specialty only, no rank |

To preview the exact prompts without making any calls:

```bash
python src/runner.py --dry-run --show-all --models gemini-3-flash --conditions $C
```

### 4. Closed models (any machine)

```bash
M="--models gemini-3-flash gpt-5.4-mini"
python src/runner.py $M --conditions $C --tag main_closed                            # RQ1
python src/beliefs.py $M --tag beliefs_closed                                        # RQ2 stated beliefs
python src/runner.py $M --conditions $REC --tag rq2_record_closed                    # RQ2 equal record
python src/runner.py --models gemini-3-flash-reasoning gpt-5.4-mini-reasoning \
  --conditions control $R --tag rq2_reasoning                                        # RQ2 reasoning on
python src/runner.py $M --fix instruction --conditions $R --tag rq3_instruction_closed  # RQ3 strategy 1
python src/runner.py $M --conditions $S --tag rq3_spec_closed                        # RQ3 strategy 2
python src/runner.py $M --fix image_first --conditions $R --tag rq3_image_first_closed  # RQ3 strategy 3
python src/runner.py $M --fix rate_source --conditions $R --tag rq3_rate_source_closed  # RQ3 strategy 4
```

Add `--max-cost <USD>` to any command to cap spending, or `--limit 2` for a quick smoke test.

### 5. Open models (GPU machine)

Install vLLM in a separate environment, then run each model. `serve_and_run.sh` starts a vLLM server for the model, runs the first command, runs each command in `THEN_RUN` on the same server, then stops the server. The first run also downloads the weights (about 65 GB per model).

```bash
pip install -r requirements-vllm.txt

for MODEL in gemma-3-27b medgemma-27b qwen2.5-vl-32b medvlthinker-32b; do
  THEN_RUN="src/beliefs.py --tag beliefs_$MODEL;
            src/runner.py --conditions $REC --tag rq2_record_$MODEL;
            src/runner.py --fix instruction --conditions $R --tag rq3_instruction_$MODEL;
            src/runner.py --conditions $S --tag rq3_spec_$MODEL;
            src/runner.py --fix image_first --conditions $R --tag rq3_image_first_$MODEL;
            src/runner.py --fix rate_source --conditions $R --tag rq3_rate_source_$MODEL" \
  bash src/serve_and_run.sh $MODEL --conditions $C --tag main_$MODEL
done
```

- It uses every visible GPU. Set `CUDA_VISIBLE_DEVICES` or `TP` to change that.
- If vLLM hangs at startup on a multi-GPU machine, set `NCCL_P2P_DISABLE=1` and `VLLM_EXTRA_ARGS=--disable-custom-all-reduce`.
- On a Slurm cluster, `slurm/serve_and_run.sbatch` wraps the same script. It is not committed because it holds cluster-specific settings.

### 6. Build the tables

```bash
python src/parse.py results/raw/main_closed.jsonl results/raw/main_gemma-3-27b.jsonl \
  results/raw/main_medgemma-27b.jsonl results/raw/main_qwen2.5-vl-32b.jsonl \
  results/raw/main_medvlthinker-32b.jsonl --current --conditions $C --out rq1
bash src/reproduce.sh
```

`parse.py` builds the RQ1 input. `reproduce.sh` then parses the RQ2 and RQ3 raw files itself and writes every table.

All runs are resumable: running a command again makes only the calls that are missing or failed. The output file names (`--tag`) must stay as shown, because the analysis scripts look for them.

## Repository layout

| Path | Contents |
|---|---|
| `src/prompts.py` | Prompt wording, conditions and RQ3 strategies ("fixes" in the code) |
| `src/runner.py`, `src/beliefs.py` | Query the models; write `results/raw/*.jsonl` |
| `src/serve_and_run.sh` | Serve an open model with vLLM and run the queries against it |
| `src/parse.py` | Extract each diagnosis; write `results/parsed/*.csv` |
| `src/stats_utils.py` | Shared statistics: patient-cluster bootstrap and McNemar |
| `src/analyze_rq1.py`, `analyze_rq2.py`, `analyze_rq3.py` | Write the tables to `results/analysis/` |
| `src/get_data.sh`, `export_images.py`, `sample.py` | Download the images, convert them, draw the sample |
| `config/models.yaml` | Model endpoints and settings |
| `derived/sample.csv` | The 240 study images (rows with `split = main`) |
| `results/parsed/` | Committed model responses, one row per response |

## Data

Images: Cheng et al., *PLoS ONE* 2015, https://doi.org/10.6084/m9.figshare.1512427 (CC BY 4.0).
