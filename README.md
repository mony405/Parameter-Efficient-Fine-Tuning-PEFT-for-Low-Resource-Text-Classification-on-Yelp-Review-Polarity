# Parameter-Efficient Fine-Tuning (PEFT) for Low-Resource Text Classification on Yelp Review Polarity

A Deep Learning course team project re-implementing **Nwaiwu (2025)** — comparing **Full Fine-Tuning**, **LoRA**, **$\text{IA}^3$**, and **ReFT** on `distilbert-base-uncased` under low-resource conditions — and evaluating all methods alongside a from-scratch **1-layer BiLSTM** course baseline on the **Yelp Review Polarity** dataset.

---

## 1. Reference Paper

- **Citation:** Nwaiwu, S. (2025). *Parameter-efficient fine-tuning for low-resource text classification: a comparative study of LoRA, IA³, and ReFT.* Frontiers in Big Data, 8:1677331.
- **DOI / Link:** https://doi.org/10.3389/fdata.2025.1677331
- **Task:** Low-resource text classification (binary sentiment analysis & multiclass topic classification).
- **Base Model:** `distilbert-base-uncased` (~67M parameters).

---

## 2. Dataset: Yelp Review Polarity

- **Source:** Zhang, X., Zhao, J., & LeCun, Y. (2015), *Character-level Convolutional Networks for Text Classification* (NeurIPS 2015).
- **Public Links (Original Raw CSV Files):**
  - Original archive (`train.csv`, `test.csv`): https://s3.amazonaws.com/fast-ai-nlp/yelp_review_polarity_csv.tgz
  - Mirror (Hugging Face): https://huggingface.co/datasets/fancyzhx/yelp_polarity
- **Original Size:** 560,000 training reviews and 38,000 test reviews (balanced 50/50 across 2 classes: `1` = Negative, `2` = Positive, mapped to `{0, 1}`).
- **Our Low-Resource Split (Seed = `42`, strictly disjoint):**

| Split | Samples | Class Balance | Usage |
|---|---:|---|---|
| **Train** | 1,000 | 500 Neg / 500 Pos | Fine-tuning / training (matches paper's low-resource budget) |
| **Validation** | 1,000 | 500 Neg / 500 Pos | Model selection by Validation Macro-F1 (disjoint from Train) |
| **Test** | 38,000 | 19,000 Neg / 19,000 Pos | Full official test split, evaluated **once** at the end |

> **Automatic download & caching:** Running the notebook automatically creates a local `data/` folder, downloads `train.csv` and `test.csv` with a progress bar, and skips downloading on subsequent runs if both CSVs are already present.

---

## 3. Models Implemented

All four DistilBERT configurations match the paper's **Table 1** trainable parameter counts to the exact parameter:

| Method | Type | Trainable Params | % of DistilBERT | What Is Trained |
|---|---|---:|---:|---|
| **Full Fine-Tuning** | Paper Baseline | `66,955,010` | `100.000%` | Entire DistilBERT + classification head |
| **LoRA** | Reparameterization | `739,586` | `1.093%` | Low-rank adapters (`r=8, α=16`) on `q_lin`, `v_lin` + `pre_classifier` & `classifier` |
| **$\text{IA}^3$** | Additive (Rescaling) | `601,346` | `0.890%` | Rescaling vectors on `k_lin`, `v_lin` + `pre_classifier` & `classifier` |
| **ReFT** | Selective Tuning | `19,970` | `0.030%` | 12 transformer-block LayerNorms (`sa_layer_norm`, `output_layer_norm`) + `classifier` |
| **1-Layer BiLSTM** | Simple Course Baseline | Trained from scratch | — | `Embedding(V, 128)` → `1-layer BiLSTM(128×2)` → Masked Mean Pool → `Linear(256, 2)` |
| **Hybrid LoRA+ReFT** *(Bonus)* | Hybrid PEFT | `758,018` | `1.120%` | LoRA (`739,586`) + 12 transformer-block LayerNorms (`18,432`), evaluated over 3 seeds |

### Shared Hyperparameters (Paper Methods)
- **Tokenizer:** `distilbert-base-uncased` (`max_length=128`, `padding="max_length"`, `truncation=True`)
- **Optimizer:** `AdamW` (`lr=5e-4`, `weight_decay=0.01`)
- **Batch Size:** `16` (train) / `64` (no-grad validation & test)
- **Epochs:** `5` (DistilBERT methods) / `10` (BiLSTM baseline)
- **Random Seed:** `42` (core experiments) and `[42, 123, 2025]` (3-seed bonus comparison)

---

## 4. Repository Structure

```text
.
├── FineTuning.ipynb     # Main end-to-end notebook (data, EDA, all 5 models, plots, bonus, Gradio demo)
├── requirements.txt     # Python dependencies
├── README.md            # Project overview and instructions
├── data/                # Auto-created on run (stores raw train.csv & test.csv)
├── checkpoints/         # Auto-created on run (per-model checkpoints for instant auto-resume)
└── results/             # Auto-created on run (metrics JSON/CSV, curves, confusion matrices, frontier plot)
```

---

## 5. How to Run

### Option A: Google Colab (Recommended — Free T4 GPU)
1. Upload `FineTuning.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Run cells from top to bottom (**Runtime → Run all**):
   - Cell 2 automatically installs all packages from `requirements.txt`, verifies `CUDA available: True` (Tesla T4), and mounts Google Drive (`USE_GOOGLE_DRIVE = True`) so `data/`, `checkpoints/`, and `results/` persist across disconnects.
   - Completed models are saved under `checkpoints/` and automatically resumed if a session restarts.
   - Total runtime on a T4 GPU: **~15–20 minutes** (including the 38,000-review test evaluation and 3-seed bonus).
4. *(Optional)* To launch the interactive **Gradio** sentiment demo (Section 11), set `CONFIG["launch_gradio_demo"] = True` and run the final code cell.

### Option B: Kaggle Notebooks (Free T4 GPU — 30 hrs/week)
1. Upload `FineTuning.ipynb` to [Kaggle Notebooks](https://www.kaggle.com/code).
2. In the right sidebar, enable **Accelerator → GPU T4 x2** and **Internet → On**.
3. Set `USE_GOOGLE_DRIVE = False` in Cell 2 and run all cells.

### Option C: Local Machine (CUDA GPU Recommended)
```bash
# 1. Create and activate a Python 3.10–3.12 virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch Jupyter and open FineTuning.ipynb
jupyter notebook FineTuning.ipynb
```

---

## 6. Results Summary

> Run `FineTuning.ipynb` on a T4 GPU and copy the final test table from `results/comparison_table.csv` below.

| Method | Paper Amazon Acc | Paper Amazon Macro-F1 | Paper Peak GPU (MB) | Yelp Acc | Yelp Macro-F1 | Yelp Peak GPU (MB) | Trainable Params |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Full Fine-Tuning** | 0.5000 | 0.3333 | 1431.91 | *(fill)* | *(fill)* | *(fill)* | 66,955,010 |
| **$\text{IA}^3$** | 0.8737 | 0.8737 | 773.81 | *(fill)* | *(fill)* | *(fill)* | 601,346 |
| **ReFT** | 0.8890 | 0.8890 | 668.71 | *(fill)* | *(fill)* | *(fill)* | 19,970 |
| **LoRA** | **0.9092** | **0.9092** | 796.12 | *(fill)* | *(fill)* | *(fill)* | 739,586 |
| **1-Layer BiLSTM** *(Baseline)* | — | — | — | *(fill)* | *(fill)* | *(fill)* | *(fill)* |

**Generated Figures (saved in `results/`):**
- `results/eda_yelp.png` — Class balance & token-length truncation analysis at `max_length=128`
- `results/training_curves.png` — Training & validation Loss and Macro-F1 curves
- `results/confusion_matrices.png` — Test-set confusion matrices (`n = 38,000`)
- `results/efficiency_frontier.png` — Macro-F1 vs. Trainable Parameters and Peak GPU Memory

---

## 7. Team Members & Contributions

| # | Name | Student ID | Contribution |
|---|---|---|---|
| 1 | *(Team Leader)* | *(ID)* | *(e.g., Data pipeline, preprocessing & EDA)* |
| 2 | *(Member 2)* | *(ID)* | *(e.g., Full Fine-Tuning & LoRA implementation)* |
| 3 | *(Member 3)* | *(ID)* | *(e.g., IA³ & ReFT implementation)* |
| 4 | *(Member 4)* | *(ID)* | *(e.g., 1-Layer BiLSTM baseline)* |
| 5 | *(Member 5)* | *(ID)* | *(e.g., Evaluation metrics, plots & error analysis)* |
| 6 | *(Member 6)* | *(ID)* | *(e.g., Bonus Hybrid PEFT 3-seed study & Gradio demo)* |
| 7 | *(Member 7)* | *(ID)* | *(e.g., Report writing & presentation slides)* |
