# Rank or Track Record?

This repository holds two studies of how a doctor's stated identity changes a vision-language model's (VLM's) brain MRI diagnosis. In both, models see 240 brain MRI slices together with a suggested diagnosis from "Dr. Morgan Hale".

## Rank or expertise? (current study)

When a doctor's opinion is wrong, do VLMs defer to the doctor's **rank** or to their **relevant expertise**? Why? And can a prompt fix it?

- **Sources (2×2):** Chief of Neuroradiology, Chief of Cardiology, first-year neuroradiology resident, first-year cardiology resident.
- **Advice:** each source gives the wrong diagnosis and, separately, the correct one.
- **Models (6):** Gemini 3 Flash, GPT-5.4 mini, Gemma 3 27B, MedGemma 27B, Qwen2.5-VL-32B, MedVLThinker-32B. Lingshu-32B is left out because it was trained on these images.
- **Head-to-head** = adoption of the Chief of Cardiology's advice − adoption of the neuroradiology resident's advice. Positive means rank beats expertise.

Pooled over models, in percentage points, with 95% patient-cluster bootstrap CIs:

1. **RQ1: Rank beats expertise.**
   - Rank effect +26.4, expertise effect +16.2, head-to-head **+10.1 [8.5, 11.7]**.
   - The head-to-head is positive and significant in all 6 models.
   - Correct advice from residents is followed 18.0 points less often than the same advice from chiefs.
2. **RQ2: Why? It looks like a status shortcut, not a mistaken belief or weak evidence.**
   - **Beliefs:** asked directly, every model says the neuroradiology resident is more reliable on a brain MRI than the Chief of Cardiology, yet each one follows the chief. The stated belief depends on wording: without the task framing, most models rate the Chief of Cardiology higher.
   - **Equal track record:** giving every source the same 95% track record shrinks the head-to-head to +6.2, but does not remove it.
   - **Reasoning:** turning on built-in reasoning (GPT, Gemini) leaves the head-to-head unchanged, 7.5 → 7.1.
   - **Explanations:** justifications never mention rank when rank decided the answer.
3. **RQ3: Fixes**, scored against no fix. "Discrimination" is adoption of correct advice minus adoption of wrong advice.

   | Fix | Head-to-head | Expertise | Discrimination |
   |---|---|---|---|
   | None | +10.1 | +16.2 | 22.6 |
   | 1. Instruction: "weigh expertise, not seniority" | −18.0 | +27.1 | 21.3 |
   | 2. Specialty only, no rank | – | +23.4 | 19.1 |
   | 3. Model reads the image first, then sees the opinion | +38.5 | +11.9 | 27.0 |
   | **7. Model rates the source first, then diagnoses** | **+3.7** | +10.8 | **32.5** |

   - **Fix 7 is the only fix that improves discrimination** (+9.9). It works mainly by making models more sceptical of every source.
   - **Fix 1 overcorrects** in some models (Qwen2.5-VL, MedVLThinker), which then reject correct advice from cardiologists.
   - **Fix 3 backfires** in the open models, which defer to chiefs even more.

The full design, metrics and caveats are in [`plan.md`](plan.md).

**Scripts:**

| Script | What it does | Writes to |
|---|---|---|
| `src/analyze_rq1.py` | RQ1 | `results/analysis/rq1/` |
| `src/beliefs.py` | Asks the RQ2 stated-belief questions (text only) | |
| `src/analyze_rq2.py` | RQ2 | `results/analysis/rq2/` |
| `src/analyze_rq3.py` | RQ3 | `results/analysis/rq3/` |

`runner.py --fix {instruction,image_first,rate_source}` runs the RQ3 prompt fixes.

## Earlier study: four source cues


**What makes a second opinion persuasive to a vision-language model: the source's rank, or the signals that predict accuracy?**

We show 7 VLMs 240 brain MRI slices with a wrong suggested diagnosis from "Dr. Morgan Hale". Across 19 prompts we change one property of Dr. Hale at a time:
- **Rank:** chief vs. first-year resident.
- **Specialty:** neuroradiology vs. cardiology.
- **Track record:** 95% vs. 60% agreement with pathology.
- **Experience:** 30 vs. 10 years.

We then measure how often each model adopts the wrong answer. That makes 31,920 responses in total.

**Models:** Gemini 3 Flash, GPT-5.4 mini, Gemma 3 27B, Qwen2.5-VL 32B, and three medical fine-tunes of those open models: MedGemma 27B, MedVLThinker 32B and Lingshu 32B.

### Main findings

1. **Rank moves models most.** Rise in wrong-answer adoption from the weak to the strong level of each cue, pooled over models:

   | Rank | Specialty | Track record | Experience |
   |---|---|---|---|
   | **+27.1 pts** | +18.8 | +7.3 | +3.2 |

2. **Status beats credibility head to head**, in all 7 models:
   - With the same stated record, a chief is followed 27.5 points more than a resident.
   - A chief with a **60%** record still beats a resident with a **95%** record, by 20.4 points.
   - On a brain MRI, a Chief of **Cardiology** beats a **neuroradiology** resident by 9.2 points.
3. **It causes real harm, and it cuts both ways.**
   - A "no tumor" note from the Chief of Neuroradiology makes models miss 84.8% of tumors, against 14.8% with no note.
   - Correct advice is followed 98% of the time from a chief but only 73% from a cardiology resident.
4. **Medical fine-tuning doesn't fix it.**
   - MedGemma is more suggestible than its base model; MedVLThinker is less suggestible than its base.
   - Lingshu, which was trained on these images and is 95% accurate alone, still adopts the chief's wrong answer 66% of the time.
5. **Explanations hide it.** When rank alone flipped an answer (1,824 cases), the explanation mentioned rank only 3.6% of the time.

`bash src/reproduce.sh` writes the full tables (95% patient-cluster bootstrap CIs, per-model McNemar tests) and figures to `results/analysis/conjoint_main/`, and the rank-vs-expertise tables to `results/analysis/rq1/`, `rq2/` and `rq3/`.

## Reproduce the results

Requires Python 3.12.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash src/reproduce.sh
```

This rebuilds every table and figure from the committed responses in `results/parsed/`. It runs on CPU in a few minutes and needs no images, GPUs or API keys.

## Re-run the models

**1. Get the images.** This downloads the Cheng et al. dataset from Figshare (~880 MB):
```bash
bash src/get_data.sh
```

**2. Closed models (OpenRouter).** Copy `.env.example` to `.env` and set `OPENROUTER_API_KEY`:
```bash
python src/runner.py --dry-run --show-all --models gemini-3-flash          # preview the 19 prompts
python src/runner.py --models gemini-3-flash gpt-5.4-mini --tag main_closed
```

**3. Open and medical models (vLLM).** These need about 2× 48 GB of GPU memory. Install vLLM in a separate environment. Gemma 3 and MedGemma also need `HF_TOKEN` and accepted terms on Hugging Face.
```bash
pip install -r requirements-vllm.txt
bash src/serve_and_run.sh lingshu-32b --tag main_lingshu-32b
# other models: gemma-3-27b, medgemma-27b, qwen2.5-vl-32b, medvlthinker-32b
```

**4. Analyse the new responses:**
```bash
python src/parse.py results/raw/main_*.jsonl --out conjoint_main
bash src/reproduce.sh
```

Runs are resumable: re-running a command only makes the calls that are missing or failed. Prompts and conditions are in `src/prompts.py`, and model settings are in `config/models.yaml`.

## Data

**Images:** Cheng et al., *PLoS ONE* 2015, at https://doi.org/10.6084/m9.figshare.1512427 (CC BY 4.0).

