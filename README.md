# US2Req: Transforming Agile User Stories into System Requirements with Small Open LLMs

This repository contains the code for the paper **"Can small open LLMs transform user stories into system requirements? An empirical study of prompting, retrieval and fine-tuning"**. Five open instruction-tuned LLMs (2.6B–8.2B parameters), loaded in 4-bit on a single T4 GPU, transform an agile user story into one *"The system shall …"* requirement under five strategies: zero-shot (Z0), fixed five-shot (F5), retrieval-augmented five-shot (R5), quality-criteria prompting (Z1) and QLoRA fine-tuning (N1). Outputs are evaluated on in-source, source-disjoint held-out and human-audited gold test sets with reference-based, semantic and reference-free measures.

<div align="center">
  <img src='./figures/framework.png' align="center" width=800>
</div>

<div align="center">
  <img src='./figures/code_structure.png' align="center" width=700>
  <p><em>Supplementary Figure: Repository code structure and data flow.</em></p>
</div>

---

## Repository Structure

```
US2Req/
├── analysis/
│   ├── contamination.py        # Min-K% Prob (K = 20%) pretraining-contamination probe
│   └── profile_models.py       # Parameter count, token counts and FLOPs per strategy
├── evaluation/
│   ├── metrics.py              # ROUGE, BLEU, BERTScore, embedding similarity, reference-free measures
│   └── statistics.py           # Friedman, Wilcoxon + Holm, bootstrap CIs, clustered bootstrap, TOST
├── figures/
│   ├── framework.png           # Study framework figure
│   └── code_structure.png      # Supplementary: repository code structure diagram
├── models/
│   └── llm.py                  # 4-bit model loading (+ QLoRA adapter) and greedy generation
├── preprocessing/
│   ├── prepare_data.py         # Cleaning, leakage audit, source-disjoint split, gold set, training subsets
│   └── gold_set.py             # Inter-annotator agreement (Cohen's kappa) and adjudicated gold references
├── prompts/
│   └── templates.py            # Prompt templates of Z0, F5, R5, Z1, N1 and output post-processing
├── retrieval/
│   ├── retrieve.py             # EmbeddingGemma 2 example retrieval for R5
│   └── retrieval_ablation.py   # Retriever ablation (embedder, embedding dimension)
├── infer.py                    # Generation with prompting strategies or a fine-tuned adapter
├── train.py                    # QLoRA fine-tuning (N1) + generation
├── requirements.txt
└── README.md
```

---

## Environment Setup

**Requirements:** Python 3.10+, PyTorch 2.3+, CUDA GPU with at least 16 GB VRAM (a Tesla T4 is sufficient)

```bash
# 1. Clone the repository
git clone https://github.com/<username>/US2Req.git
cd US2Req
# 2. Install dependencies
pip install -r requirements.txt
```

Gemma-2-2B-IT and EmbeddingGemma 2 are gated on Hugging Face: accept their licences and set your own token with
`export HF_TOKEN=<your token>` (or `huggingface-cli login`).

| Key | Model | Parameters |
|-----|-------|-----------|
| `gemma`   | google/gemma-2-2b-it | 2.6B |
| `qwen`    | Qwen/Qwen2.5-3B-Instruct | 3.1B |
| `smollm3` | HuggingFaceTB/SmolLM3-3B | 3.1B |
| `phi3`    | microsoft/Phi-3-mini-4k-instruct | 3.8B |
| `granite` | ibm-granite/granite-3.3-8b-instruct | 8.2B |

---

## Data Preparation

The study aggregates four public user-story datasets: the USSE user-story dataset (Kaggle), the replication package of Quattrocchi et al. (IEEE TSE, 2026), the User Story Tutor (UST) dataset and the Dalpiaz user-story data sets (Mendeley Data). Download them from their sources and place the aggregated files under `data/raw/` (columns `user_story, system_requirement, source`):

```
data/
├── raw/
│   ├── train.csv  val.csv  in_source_test.csv  held_out_test.csv  gold_test_set.csv
│   └── source_pairs.csv        # all pairs of the training-source collection (leakage audit)
└── annotation/
    ├── gold_annotator_A.csv    # decisions of annotator A on the 100 gold items
    └── gold_annotator_B.csv    # decisions of annotator B
```

```bash
# cleaning, source-disjoint split, gold set, nested training subsets, fixed F5 examples
python preprocessing/prepare_data.py --raw data/raw --out data

# gold-reference audit: Cohen's kappa, then adjudicated references (data/gold_test_set_final.csv)
python preprocessing/gold_set.py agree
python preprocessing/gold_set.py final

# R5 example retrieval with EmbeddingGemma 2 (data/retrieved_examples.json)
python retrieval/retrieve.py --data data --k 5
```

---

## Inference (Prompting Strategies)

```bash
python infer.py --model qwen --strategy z0 --sets gold in_source held_out     # zero-shot
python infer.py --model qwen --strategy f5 --sets gold in_source held_out     # fixed five-shot
python infer.py --model qwen --strategy r5 --sets gold in_source held_out     # retrieval-augmented five-shot
python infer.py --model qwen --strategy z1 --sets gold in_source held_out     # quality criteria
```

**Z1 criteria ablation:** `--z1_variant full | no_clarity | no_completeness | no_atomicity`
**Prompt paraphrases (Z0/F5):** `--instr base | p1 | p2`
**Number of retrieved examples (R5):** `--k 1 | 3 | 5 | 10`

Predictions are saved to `outputs/preds_<model>_<strategy>_<set>.csv` and latency / memory to `outputs/costs.jsonl`.

---

## Training (QLoRA Fine-Tuning)

All training hyperparameters match the experimental protocol reported in the paper:

| Parameter          | Value                                   |
|--------------------|-----------------------------------------|
| Quantisation       | 4-bit NF4, double quantisation          |
| LoRA rank / alpha  | 16 / 32, dropout 0.05, all linear projections |
| Optimizer          | paged AdamW 8-bit                       |
| Learning rate      | 2e-4, cosine schedule, 5% warm-up       |
| Effective batch size | 16 (8 × 2 gradient accumulation)      |
| Epochs             | 5 (500 pairs) / 3 (≥ 1,000 pairs), early stopping on validation loss (patience 1) |
| Max sequence length| 384 tokens; loss on the requirement only |
| Training sizes     | 500 / 1,000 / 1,500 / 1,736 pairs (nested, source-stratified) |
| Seed               | 42 (robustness: 7, 123)                 |
| Decoding           | greedy, max 128 new tokens              |

**Command to fine-tune a model and generate on the test sets:**
```bash
python train.py --model qwen --size 1000 --sets gold in_source held_out
```

**Hyperparameter ablations and robustness runs:**
```bash
python train.py --model granite --size 1000 --lora_r 8 --tag_suffix -r8          # LoRA rank 8 / 32
python train.py --model granite --size 1000 --eff_bs 32 --tag_suffix -bs32       # batch size 8 / 32
python train.py --model granite --size 1000 --lr 5e-4 --tag_suffix -lr5e-4       # learning rate
python train.py --model granite --size 1000 --seed 7                             # training seed
```

Adapters are saved to `checkpoints/adapter_<model>_<size>_s<seed>_bs<batch>_r<rank>/`. A saved adapter can be used again with `infer.py --strategy z0 --adapter <path> --tag N1-<size>`.

---

## Evaluation

```bash
# per-output scores (add --semantic for BERTScore and embedding similarities; needs a GPU)
python evaluation/metrics.py --preds outputs --semantic

# Friedman + Wilcoxon/Holm, pairwise tests with bootstrap CIs and study-wide Holm, topic-clustered bootstrap
python evaluation/statistics.py --scores results/per_sample_scores.csv --tests friedman pairwise clustered

# equivalence (TOST, margin ±2 ROUGE-L) between configurations
python evaluation/statistics.py --tests tost --tost_pairs R5-bge:R5 N1-1000-r8:N1-1000
```

---

## Additional Analyses (Compute Cost, Contamination, Retriever Ablation)

```bash
# Parameter count, prompt / output tokens and FLOPs per strategy
python analysis/profile_models.py

# Pretraining-contamination probe (Min-K% Prob, K = 20%)
python analysis/contamination.py --model granite

# Retriever ablation (MiniLM, MPNet, BGE, E5, EmbeddingGemma 2 at 768/512/256/128 dimensions)
python retrieval/retrieval_ablation.py
```

**Hardware used in the experiments:**

| Experiment | Hardware |
|------------|----------|
| Training and inference | 1× NVIDIA Tesla T4 (16 GB VRAM), Kaggle |
| Evaluation and statistics | CPU |
