# PLUMED — Plutchik LLM Utterances with Multi-level Emotion Data (v1.0)

Short English utterances (26,631) generated with large language models and labelled with the 33 fine-grained categories of Plutchik's wheel of emotions: 8 primary emotions, 16 intensity variants, 8 affective states (primary dyads) and *neutral*. Companion resource of the paper *PLUMED, A Synthetic Plutchik-Grounded Corpus for Fine-Grained Emotion Recognition in Text* (Neural Computing and Applications, 2026).

**License:** CC BY-NC-SA 4.0 (`LICENSE.txt`). **Citation:** see `CITATION.cff`. **Code:** GitHub repository (https://github.com/LabEMORE/PLUMED_code).


## Abstract
Fine-grained emotion modeling in text is limited by the scarcity of datasets that go beyond coarse basic-emotion taxonomies. This paper introduces PLUMED, a synthetic corpus grounded in Plutchik’s model, designed to represent not only primary emotions but also intensity-specific variants and composed affective states. The corpus was generated through large language models, chosen after a comparative study, using structured prompting, and then filtered through post-generation semantic and quality checks. The resulting resource supports hierarchical emotion classification and semantic similarity analysis, providing a benchmark for fine-grained affective computing on short utterances. Experimental validation shows that the dataset is semantically coherent with its target labels and can effectively support classification for primary and intensity-specific emotion recognition. A zero-shot cross-dataset evaluation on two human-annotated corpora (i.e., GoEmotions and XED) further shows that a classifier trained only on the synthetic corpus transfers to naturally occurring text well above chance and majority baselines, with errors concentrated on adjacent emotions. These results position the corpus as a useful benchmark and training resource for emotion-aware NLP and affective computing research.


## Files

| File | Rows | Content |
|---|---:|---|
| `plumed_corpus.csv` | 26,631 | Full corpus (development set + held-out test set). |
| `plumed_development.csv` | 23,331 | Development set: semantic validation, model selection, training/validation/test of the heads. |
| `plumed_heldout_test.csv` | 3,300 | Held-out test set, exactly 100 utterances per fine-grained label, never used for training or selection. |
| `label_counts.csv` | — | Utterances per (part, mapped_label, fine_label). |
| `models/head_primary.pt` | — | Trained 8-way primary-emotion classification head (PyTorch state dict, 4.2 MB). |
| `models/head_secondary_<emotion>.pt` | — | Eight 3-way intensity heads. |
| `models/heads_metadata.json`, `models/label_encoder_classes*.npy` | — | Output order of each head, best checkpoint, validation accuracy. |
| `DATASHEET.md` | — | Datasheet for datasets (Gebru et al., 2021). |
| `prompt/PROMPT_primary_intensity.txt` | — | Full text of the generation prompt for primary emotions and intensity variants (as used). |
| `prompt/METAPROMPT_plumed.txt`, `prompt/README.md` | — | Parametrised template of the generation prompt (variables listed first) with the variable sets for primary/intensity (as used), affective states and neutral (reconstructed). |
| `SHA256SUMS.txt` | — | SHA-256 checksums of every file in this deposit (`sha256sum -c SHA256SUMS.txt`). |

All CSV files are UTF-8, comma-separated, header row, no index column.

## Columns

| Column | Values |
|---|---|
| `id` | `P<part>_<row>` |
| `sentence` | the utterance (1–28 words) |
| `fine_label` | one of 33 labels: 8 primaries; 16 intensity variants (`annoyance, rage, interest, vigilance, boredom, loathing, apprehension, terror, serenity, ecstasy, pensiveness, grief, distraction, amazement, acceptance, admiration`); 8 affective states (`love, submission, awe, disapproval, remorse, contempt, aggressiveness, optimism`); `neutral` |
| `mapped_label` | 17 labels: intensity variants mapped to their primary; affective states and `neutral` unchanged |
| `primary_emotion` | the primary emotion when `mapped_label` is one of the 8 primaries, empty otherwise |
| `category_type` | `primary` / `intensity_variant` / `affective_state` / `neutral` |
| `part` | `1` development set, `2` held-out test set |
| `overlap_part1` | `1` for the 17 held-out utterances whose text also occurs in the development set (16 affective states, 1 primary); see DATASHEET §Cleaning |

## Label structure (Plutchik)

| Primary | mild variant | intense variant | Development-set counts (mild / primary / intense) |
|---|---|---|---|
| anger | annoyance | rage | 670 / 668 / 613 |
| anticipation | interest | vigilance | 670 / 664 / 676 |
| disgust | boredom | loathing | 1,034 / 670 / 670 |
| fear | apprehension | terror | 622 / 670 / 670 |
| joy | serenity | ecstasy | 487 / 655 / 699 |
| sadness | pensiveness | grief | 670 / 670 / 745 |
| surprise | distraction | amazement | 670 / 670 / 670 |
| trust | acceptance | admiration | 820 / 670 / 742 |

Affective states (development set): love 699, aggressiveness 676, awe / contempt / disapproval / optimism / remorse / submission 620 each; neutral 1,771. Held-out test set: 100 per label. The development set is therefore approximately, not exactly, balanced (27 of 33 labels between 620 and 670).

## Using the heads
```python
import torch
from transformers import AutoTokenizer, AutoModel
tok = AutoTokenizer.from_pretrained("sentence-transformers/all-roberta-large-v1")
enc = AutoModel.from_pretrained("sentence-transformers/all-roberta-large-v1").eval()
head = torch.load("models/head_primary.pt")               # dense.weight/bias, out_proj.weight/bias
labels = ["anger","anticipation","disgust","fear","joy","sadness","surprise","trust"]
x = tok(["My cousin waved from his shiny new bike"], return_tensors="pt", truncation=True, max_length=256)
with torch.no_grad():
    cls = enc(**x).last_hidden_state[:, 0, :]
    h = torch.tanh(cls @ head["dense.weight"].T + head["dense.bias"])
    logits = h @ head["out_proj.weight"].T + head["out_proj.bias"]
print(labels[logits.argmax()])
```
Equivalently, load the head into `RobertaForSequenceClassification(num_labels=8)` from the same backbone (`model.classifier.load_state_dict(...)`, prefix `classifier.`). Reported performance of this head: accuracy 0.8369 on the internal test split of the development set, 0.9229 on the 2,400 primary-labelled utterances of the held-out test set, 0.340 zero-shot on XED (8 primaries) and 0.390 / 0.511 (all outputs / restricted to the six shared labels) on GoEmotions single-label comments.

## Intended use and limits (short)
Research benchmark for fine-grained and hierarchical emotion classification, pre-training/augmentation for Plutchik-structured tasks, studies of affective structure in embedding spaces. Not validated for decisions about individuals, clinical or forensic use, or deployment on real users without domain adaptation. Utterances are synthetic (GPT-3.5 and LLaMA-2 uncensored), short, decontextualized, English, single-label; some are explicit or offensive by design of the *uncensored* generator. Full discussion in `DATASHEET.md` and in Sect. 5 of the paper.
