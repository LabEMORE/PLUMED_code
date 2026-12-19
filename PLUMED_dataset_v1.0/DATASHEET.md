# Datasheet — PLUMED (Plutchik LLM Utterances with Multi-level Emotion Data) v1.0
Following Gebru et al., "Datasheets for Datasets", CACM 2021. Dataset DOI: 10.21227/7e3x-xy44; code: https://github.com/LabEMORE/PLUMED_code.

## Motivation
**Purpose.** To provide a text resource that jointly encodes the three levels of Plutchik's model — primary emotions, intensity variants and primary dyads (affective states) — for training and benchmarking fine-grained and hierarchical emotion classifiers on short utterances. Existing text datasets cover coarse basic-emotion sets or flat label spaces; none encodes intensity and dyads together.
**Creators.** EMORE Lab, University of Perugia (Italy): Marco Amici, Mattia Polticchia, Emanuele Florindi, Valentina Franzoni.

## Composition
**Instances.** 26,631 English utterances, each with one fine-grained label (33 classes) and its mapped label (17 classes). Development set: 23,331; held-out test set: 3,300 (100 per fine-grained label). Per-label counts: `label_counts.csv` and README.
**Balance.** The development set targeted 620–670 utterances per label; 27 labels lie in this range, five are above (neutral 1,771; boredom 1,034; acceptance 820; grief 745; admiration 742) and one below (serenity 487). The held-out test set is exactly balanced.
**Length.** 1–28 words (mean 6.98, median 7); 4–140 characters.
**Relations between instances.** None (independent utterances). 17 held-out utterances are textually identical to a development-set utterance (flag `overlap_part1`); 13 of them carry the same fine label in both sets, 4 differ (e.g. "I'm so tired of this": *boredom* in the held-out test set, *aggressiveness* in the development set).
**Splits.** Development set / held-out test set fixed before any experiment. Within the development set the paper uses a class-balanced pool (1,200 per primary emotion, `random_state=42`) split 70/10/20 (`random_state=42`); the split is reproducible with the released code.
**Errors, noise, redundancy.** Labels are assigned at generation time ("silver" labels): no independent crowd annotation. The development set contains no duplicated utterance and no utterance with conflicting labels. Some utterances are explicit, vulgar or aggressive (LLaMA-2 *uncensored*), which is intended coverage of direct affective language.
**Confidentiality / offensive content.** No personal data: utterances are generated, not collected. Offensive content is present in the anger/disgust/contempt/aggressiveness area.
**Sub-populations, identification of individuals.** Not applicable; any resemblance of a generated first-person utterance to a real person is coincidental.

## Collection process
**Generation.** Zero-shot prompting (no example utterances in the prompt) with two generators: GPT-3.5, accessed through the ChatGPT chat interface in independent sessions without memory across sessions, and LLaMA-2 uncensored (7B parameters, 4-bit quantization) run locally through Ollama; both with default decoding settings. Both generators received the same prompts. Generation proceeded in batches: each call requested 100 labelled utterances balanced over the 24 primary/intensity labels, in the format `sentence,emotionlabel1,emotionlabel2`; analogous prompts were used for the eight affective states and for *neutral*. The prompt specified the label space and the ordering of the intensity variants, required the emotion to be conveyed by the situation rather than by explicit emotion words, required adjacent intensities to be realized by different scenarios, imposed diversity constraints (topics, syntax, length, grammatical person, no templates or paraphrases), fixed the output format and asked the model to self-verify the batch. The full text of the primary/intensity prompt is in `prompt/PROMPT_primary_intensity.txt`; a parametrised template with the variable sets for the three prompt families is in `prompt/METAPROMPT_plumed.txt` (the affective-state and neutral sets are reconstructions, the original wording of those two prompts was not archived).
**Who.** The authors; no crowd workers, no compensation involved.
**Timeframe.** Academic year 2024–2025.
**Ethical review.** Not required (no human subjects). See the Ethical Impact Statement of the paper.

## Preprocessing / cleaning / labelling
**Filtering.** Removal of empty or truncated generations, exact duplicates, syntactically ill-formed outputs, and outliers by Sentence-T5 utterance–label similarity; the number of items removed at each step was not recorded.
**Verification.** The four authors checked the retained utterances: two reviewed a random 25% sample and two performed spot checks on the remainder, flagging utterances whose label was judged incorrect or ambiguous; flagged cases were resolved by majority decision and removed or relabelled. This was a quality control, not an independent re-annotation: no inter-annotator agreement statistics were computed.
**Automatic validation.** Sentence-T5 utterance–label cosine similarity (per-class means 0.72–0.79 for primaries, 0.720–0.789 for intensity variants, 0.734–0.799 for affective states); kNN class discriminability over several sentence encoders (best: sentence-t5-large, 0.84 accuracy on a balanced 9-class subset); supervised heads (primary accuracy 0.8369 on the internal test split of the development set, 0.9229 on the held-out test set).
**Release cleaning (v1.0).** Held-out test set: three malformed rows of the original file (whole line quoted, so labels merged into the sentence field) dropped — they were 101st items of their label and were never used; one label typo (`aggressivenes`) corrected; `overlap_part1` flag added. No utterance text was modified. Raw files are kept by the authors.

## Uses
**Used for.** Semantic validation and supervised hierarchical classification in the companion paper; zero-shot transfer to GoEmotions and XED (paper, Sect. 3.7).
**Suitable for.** Benchmarking fine-grained / hierarchical emotion classification; pre-training or augmentation for Plutchik-structured tasks followed by domain adaptation; studying affective structure in embedding spaces; comparing prompts and generators.
**Not suitable for.** Any decision about individuals; clinical, forensic, hiring or educational screening; deployment on real users without domain-specific validation, bias analysis and human oversight; estimating the prevalence of emotions in any population (label frequencies reflect the sampling design). Frequency of *trust*-like calm/positive statements induces a known over-prediction of *trust* on real text (paper, Sect. 4).
**Known biases.** Generator biases (cultural, linguistic, normative); English only; short decontextualized utterances; single-label; the *uncensored* generator yields a more explicit register for negative emotions.

## Distribution
IEEE DataPort (doi: 10.21227/7e3x-xy44); code on GitHub (https://github.com/LabEMORE/PLUMED_code). License CC BY-NC-SA 4.0. No fees, no export controls. The frozen backbone (all-roberta-large-v1) and the external datasets (GoEmotions, XED) are not redistributed.

## Maintenance
Contact: Valentina Franzoni, valentina.franzoni@unipg.it. Errata and versions will be released on the same DOI (new version) and announced in the GitHub repository. Contributions (re-annotations, translations) are welcome as issues/pull requests; older versions remain available.
