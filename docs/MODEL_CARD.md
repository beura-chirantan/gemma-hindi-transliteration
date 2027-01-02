---
base_model: google/gemma-3-1b-it
library_name: peft
language:
- hi
tags:
- transliteration
- lora
---

# Fine-tuned Gemma 3 1B for Hindi transliteration

[Try the interactive Space](https://huggingface.co/spaces/chiruuuu/gemma-hindi-transliteration) · [Colab fallback](https://colab.research.google.com/github/beura-chirantan/gemma-hindi-transliteration/blob/submission-ready/notebooks/04_demo.ipynb)

## Model description

This model converts Hindi between Roman script and Devanagari while keeping the language the same. It handles individual words and complete sentences in both directions.

| Direction | Input | Model output |
|---|---|---|
| Roman → Devanagari | `namaste` | नमस्ते |
| Devanagari → Roman | घर | `ghar` |
| Roman → Devanagari | `main ghar mein hoon` | मैं घर में हूँ। |

A single LoRA adapter fine-tuned on Dakshina Hindi works with [Gemma 3 1B IT](https://huggingface.co/google/gemma-3-1b-it). For individual words, the inference code ranks candidate spellings using phonetic similarity and model probabilities. For sentences, Gemma reads the full message to resolve ambiguous spellings.

**What to download** — This repository contains the adapter and scoring settings. The base model requires separate access. Use the [inference code](https://github.com/beura-chirantan/gemma-hindi-transliteration/blob/main/hindi/inference.py) to reproduce the word ranking.

```text
Gemma 3 1B IT + shared LoRA adapter
  ├─ Word     → five beams → spelling and probability scores → one answer
  └─ Sentence → whole-message prompt → greedy generation
```

## Run fine-tuned Gemma

The [GitHub repository](https://github.com/beura-chirantan/gemma-hindi-transliteration) includes the word ranking code and frozen coefficients. Install it in a CUDA environment with access to the base model.

```bash
python -m pip install git+https://github.com/beura-chirantan/gemma-hindi-transliteration.git@13b6b2dc3dc9f10deaf1464601ee07041861719a
hf auth login
```

Load the published adapter directly.

```python
from hindi.inference import Transliterator

engine = Transliterator("chiruuuu/gemma-3-1b-hindi-transliteration")
print(engine.predict("ghar", "r2i", "word"))
print(engine.predict("मैं घर में हूँ।", "i2r", "sentence"))
```

## Dakshina Hindi test results

The rank-16 shared adapter targets attention and MLP projections. Training used [Dakshina](https://github.com/google-research-datasets/dakshina) Hindi word train data and the training portion of sentence dev. The test split was reserved for evaluation.

| Direction | Word accuracy | Word CER | Sentence WER | Sentence CER |
|---|---:|---:|---:|---:|
| Roman → Hindi | 43.40% | 19.58% | 29.60% | 18.92% |
| Hindi → Roman | 69.76% | 7.36% | 36.64% | 15.08% |

The word scores include candidate expansion for Roman input and reranking in both directions. Sentence scores use greedy decoding. Informal abbreviations and identifiers may require review. Evaluation covers Hindi only.

## Hindi validation results

The adapter stays fixed. Each row compares decoding settings on the same inputs. These experiments are separate from the official test comparison.

| Method | Roman → Hindi | Hindi → Roman |
|---|---:|---:|
| Word accuracy · first beam → default ranking | 36.38% → 43.39% | 64.16% → 69.16% |
| Word accuracy · default → optional spelling score | 43.39% → 43.51% | 69.16% → 70.12% |
| Word CER · default → optional spelling score | 19.16% → 19.09% | 7.15% → 6.84% |
| Sentence WER · greedy → three beams | 28.45% → 26.94% | 33.83% → 33.55% |
| Sentence CER · greedy → three beams | 18.10% → 17.05% | 13.29% → 12.64% |

The spelling score uses letter pairs such as *gh* for घ. Across 4,321 Roman and 2,500 Devanagari words, it added 5 and 24 correct answers respectively. The sentence comparison used 500 pairs. These settings were explored on validation data and remain optional.

[Validation methods and error counts](https://github.com/beura-chirantan/gemma-hindi-transliteration/blob/5750a93663ee73726aa4ffb786a567ca38a0272e/docs/BENCHMARKS.md). The spelling score is available in the [experimental source revision](https://github.com/beura-chirantan/gemma-hindi-transliteration/tree/5750a93663ee73726aa4ffb786a567ca38a0272e) with `--spelling`. The installation command above reproduces the default decoder. The Space checkbox does not enable the spelling score.

## Optional decoding settings

The default settings produce the test results above. The Space also offers an experimental mode for Roman input. It skips additional vowel-sign candidates for words and uses three beams for sentences. Hindi-to-Roman decoding stays unchanged.

- On 4,321 Roman validation words, both settings returned 1,875 correct predictions. One answer improved and one regressed. Median latency on 12 short words repeated twice on a T4 fell from 504 to 428 ms.
- On 500 validation sentences, three beams reduced Roman-to-Hindi WER from 28.45% to 26.94%. Median latency on six short sentences repeated twice rose from 434 to 465 ms.

These are development measurements. Hosted latency also depends on the ZeroGPU queue.

## References

| Topic | Sources |
|---|---|
| Model and data | [Gemma 3 Technical Report](https://arxiv.org/abs/2503.19786) · [Dakshina paper](https://aclanthology.org/2020.lrec-1.294/) · [Dataset documentation](https://github.com/google-research-datasets/dakshina) |
| Hindi and Indic transliteration | [Context-aware transliteration](https://aclanthology.org/2024.cl-2.2/) · [LIPI](https://aclanthology.org/2026.wat-1.2/) · [Aksharantar](https://aclanthology.org/2023.findings-emnlp.4/) · [Hindi back-transliteration](https://aclanthology.org/2025.indonlp-1.15/) |
| Shared model and adaptation | [LoRA](https://arxiv.org/abs/2106.09685) · [Multilingual translation with a shared model](https://aclanthology.org/Q17-1024/) |
| Task sampling | [Adaptive scheduling](https://arxiv.org/abs/1909.06434) · [Dynamic sampling](https://aclanthology.org/2020.acl-main.86/) · [MultiUAT](https://aclanthology.org/2021.emnlp-main.580/) |
| Learning schedules and replay | [Sockeye](https://arxiv.org/pdf/1712.05690#page=7) · [Self-generated replay](https://aclanthology.org/2024.naacl-long.10/) · [Adaptive memory replay](https://arxiv.org/abs/2404.12526) |
| Beam search and ranking | [GNMT](https://arxiv.org/pdf/1609.08144#page=12) · [Beam search and rescoring](https://aclanthology.org/D18-1342/) · [NEWS transliteration](https://aclanthology.org/W18-2410/) · [Phonetic reranking](https://aclanthology.org/P11-1041/) |
| Spelling features | [Cross-script similarity](https://aclanthology.org/L10-1480/) · [Hindi schwa prediction](https://aclanthology.org/2020.acl-main.696/) |
| Evaluation | [Model selection and selection bias](https://www.jmlr.org/papers/v11/cawley10a.html) |
