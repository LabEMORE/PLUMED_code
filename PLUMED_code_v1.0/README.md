# PLUMED — Plutchik LLM Utterances with Multi-level Emotion Data: code

Code accompanying the paper *PLUMED, A Synthetic Plutchik-Grounded Corpus for Fine-Grained Emotion Recognition in Text* (Neural Computing and Applications, 2026; authors listed in `CITATION.cff`).
The corpus and the trained classification heads are deposited on **IEEE DataPort** (doi: 10.21227/7e3x-xy44). This repository contains the training, validation and evaluation code and the outputs of the external evaluation.

License: **CC BY-NC-SA 4.0** (see `LICENSE`) — free to share and adapt with attribution, not for commercial use.

## Abstract
Fine-grained emotion modeling in text is limited by the scarcity of datasets that go beyond coarse basic-emotion taxonomies. This paper introduces PLUMED, a synthetic corpus grounded in Plutchik’s model, designed to represent not only primary emotions but also intensity-specific variants and composed affective states. The corpus was generated through large language models, chosen after a comparative study, using structured prompting, and then filtered through post-generation semantic and quality checks. The resulting resource supports hierarchical emotion classification and semantic similarity analysis, providing a benchmark for fine-grained affective computing on short utterances. Experimental validation shows that the dataset is semantically coherent with its target labels and can effectively support classification for primary and intensity-specific emotion recognition. A zero-shot cross-dataset evaluation on two human-annotated corpora (i.e., GoEmotions and XED) further shows that a classifier trained only on the synthetic corpus transfers to naturally occurring text well above chance and majority baselines, with errors concentrated on adjacent emotions. These results position the corpus as a useful benchmark and training resource for emotion-aware NLP and affective computing research.

## Layout

| Folder | Content |
|---|---|
| `training/original_PLUMED_scripts/` | `Primary_head.py` (8-way primary-emotion head) and `Secondary_head_<emotion>.py` (one 3-way intensity head per primary). Frozen `sentence-transformers/all-roberta-large-v1`, Hugging Face `Trainer`, seed 42. These are the scripts that produced the released checkpoints. |
| `similarity/` | `similarity_graph_dataset.py`: utterance–label cosine similarity with `sentence-t5-base` (semantic fidelity, Sect. 3.3). `Evaluation_similarity_metrics.py`: leave-one-out kNN over 8 similarity measures and several sentence encoders. `fidelity_stats.py`: per-utterance and per-label fidelity statistics (Table 5). `intra_inter_similarity.py`: intra/inter-class similarity (Table 5) and proximity of the held-out set to the training pool (Sect. 4). |
| `hierarchical_inference/` | Two-stage inference (primary head → intensity head), evaluation on the held-out test set (`Hierarcy_model_test_def.py`), error analysis (`Cross_check.py`), meta-class confusion matrices. | 
| `dyads/` | Detection of affective states (primary dyads) from the top-k primary probabilities and Sentence-T5 similarity to composed labels, with cosine, FAISS and Tanimoto variants and a dynamic threshold (exploratory scripts from PLUMED). `dyads_eval_heldout.py` produces the held-out compositional analysis of Table 11 (needs `results/fidelity/sent_emb.npy`, written by `similarity/fidelity_stats.py`). |
| `external_eval/` | Zero-shot evaluation on GoEmotions and XED (Sect. 3.7 and 4 of the paper), prior-shift diagnostic, re-training controls, paper-style confusion matrices, and all outputs. |
| `prompt/` | Generation prompt of the corpus: `PROMPT_primary_intensity.txt` (as used) and `METAPROMPT_plumed.txt`, a parametrised template with the variable sets for primary/intensity, affective states and neutral (the last two reconstructed); same folder as in the data deposit. |

## Reproducing the paper

Requirements: `pip install -r requirements.txt`. The backbone is downloaded from the Hugging Face hub on first use. Place the corpus files from the IEEE DataPort deposit in `data/` and the heads in `models/`.

**1. Train the heads (GPU recommended).**
`python training/original_PLUMED_scripts/Primary_head.py` reads `final_emotion_dataset.csv` (= `plumed_development.csv` with the original column names `sentence, emotion_label1, emotion_label2`), undersamples 1,200 utterances per primary emotion (`random_state=42`, pooled intensity variants), splits 70/10/20 (`random_state=42`) and trains the head (AdamW 3e-5, weight decay 1e-3, batch 16, ≤12 epochs, early stopping on validation accuracy, patience 1). Secondary heads: 1,800 utterances per emotion (600 per intensity level), patience 2.

**2. Zero-shot external evaluation** (`external_eval/`, CPU is enough, ~20 min):
```
python download_data.py                       # GoEmotions test split + XED en-annotated, with SHA-256 checks
python plutchik_external_eval.py --model <path-to-primary-head> --data data --out results [--time-budget 150]
python oracle_prior_check.py                  # prior-shift and oracle-marginal diagnostics on the saved logits
python make_paper_style_cm.py                 # Fig. 5
```
Outputs (already included in `results/`): `results.json`, `summary.md`, `run_log.txt`, per-item predictions (`*_predictions.csv`) and logits (`*_logits.npy`), confusion matrices (CSV/PNG, normalised versions in `figs/` and `figs_pct/`), bootstrap 95% CIs (1,000 resamples, in `results.json`), `oracle_prior_check.*`, `dyads/` (held-out dyad evaluation and logits), `fidelity/` (per-utterance, per-label and intra/inter similarity statistics), `data_audit.json` with the checksums of the external files. `SHA256SUMS.txt` at the root lists the checksum of every file in this repository.

**3. Seed-variance and label-space controls (Table 10)** — trains heads on cached frozen-encoder features, so it runs on CPU in minutes:
```
python embed_cls.py --model <primary-head> --data data --set part1_primary --out emb   # also part2_primary, goemotions_strict6, xed_primary8
python train_heads.py --emb emb --out results/retrain --published <primary-head>       # reproduces 0.8369 / 0.9229 exactly
python train_heads.py --emb emb --out results/retrain --config rep8 --seeds 42 0 1 2 3 4 5 6 7 8   # also C8, B8, A6, B6
python analyze_retrain.py emb results/retrain                                           # summary.md / summary_per_seed.csv
```
`results/retrain/` already contains the per-seed outputs (`<config>_seed<k>.json`, 50 runs), `published_on_reconstructed_split.json` and the summaries.
```
```
`embed_cls.py` checks on the first batch that `classifier(last_hidden_state) == model(...).logits`, i.e. that the cached features are exactly the input of the head. The only deviation from `Trainer` training is that the frozen encoder is run in eval mode (no encoder dropout).

**4. kNN tie-breaking check (Sect. 4, CS vs FS)**: `python external_eval/knn_tie.py` reproduces the regularities discussed in the paper from the accuracies of the selection stage.

## Label conventions
Primary head outputs, in order: `anger, anticipation, disgust, fear, joy, sadness, surprise, trust` (scikit-learn `LabelEncoder`, alphabetical). Each secondary head outputs the three intensity labels of its emotion in alphabetical order (see `heads_metadata.json` in the data deposit).

## Notes on provenance
The scripts are released as run, with cosmetic edits only (no absolute paths, no credentials; comments and console messages translated into English). Datasets used for external evaluation are not redistributed: the per-item prediction files (`*_predictions.csv`) contain only the item id (GoEmotions comment id; XED row index `xed-<n>` of `en-annotated.tsv`) and a SHA-256 hash of the normalized text, and `download_data.py` fetches the texts from the official GoEmotions and XED repositories. Re-running `plutchik_external_eval.py` on the downloaded data writes the texts back into the prediction files locally.
