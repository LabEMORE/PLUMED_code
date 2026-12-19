# prompt/ — generation prompts of the PLUMED corpus

| File | Status |
|---|---|
| `PROMPT_primary_intensity.txt` | **As used.** Verbatim text of the zero-shot prompt that generated the primary-emotion and intensity-variant utterances (24 fine labels), provided by the author who ran the generation. |
| `METAPROMPT_plumed.txt` | Parametrised template of the same prompt: the variables are listed at the top, followed by the template and three variable sets. Set A reproduces `PROMPT_primary_intensity.txt` exactly. Sets B (affective states / primary dyads) and C (neutral) are **reconstructions** of the "analogous prompts" described in `DATASHEET.md`, whose exact wording was not archived; they are provided so that the generation procedure can be re-run, not as the literal text used in 2024–2025. |

Generation setting (all sets): one call = one batch of 100 labelled lines in the format `sentence,emotionlabel1,emotionlabel2`; zero-shot (no example utterances); generators GPT-3.5 through the ChatGPT chat interface in independent sessions without memory across sessions, and LLaMA-2 uncensored 7B (4-bit quantization) through Ollama; default decoding settings; same prompt to both generators. Post-generation filtering and the authors' verification are described in `DATASHEET.md` ("Preprocessing / cleaning / labelling").

Column names in the released CSV files: `fine_label` = `emotionlabel1`, `mapped_label` = `emotionlabel2` (for intensity variants `mapped_label` is the primary emotion; for affective states and `neutral` it equals `fine_label`).
