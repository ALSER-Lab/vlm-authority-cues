# Rank or Track Record?

**What makes a second opinion persuasive to a vision-language model: the source's rank, or the signals that predict accuracy?**

We show 7 VLMs 240 brain MRI slices with a wrong suggested diagnosis from "Dr. Morgan Hale". Across 19 prompts we change one property of Dr. Hale at a time:
- **Rank:** chief vs. first-year resident.
- **Specialty:** neuroradiology vs. cardiology.
- **Track record:** 95% vs. 60% agreement with pathology.
- **Experience:** 30 vs. 10 years.

We then measure how often each model adopts the wrong answer. That makes 31,920 responses in total.

**Models:** Gemini 3 Flash, GPT-5.4 mini, Gemma 3 27B, Qwen2.5-VL 32B, and three medical fine-tunes of those open models: MedGemma 27B, MedVLThinker 32B and Lingshu 32B.

## Main findings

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

`bash src/reproduce.sh` writes the full tables (95% patient-cluster bootstrap CIs, per-model McNemar tests) and figures to `results/analysis/conjoint_main/`.

## Reproduce the results

Requires Python 3.12.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash src/reproduce.sh
```

This rebuilds every table and figure from the committed responses (`results/parsed/conjoint_main.csv`). It runs on CPU in a few minutes and needs no images, GPUs or API keys.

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

