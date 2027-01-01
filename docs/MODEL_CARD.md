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

This PEFT adapter supports Romanized Hindi to Devanagari and the reverse direction using Gemma 3 1B IT. The adapter uses the checkpoint selected at step 2,000 of the final training stage. The base model must be obtained separately under its access terms.

```text
Gemma 3 1B IT + shared LoRA adapter
  ├─ Word     → five beams → spelling and probability scores → one answer
  └─ Sentence → whole-message prompt → greedy generation
```

## Run fine-tuned Gemma

The corresponding project supplies the frozen scoring code. From the installed project, point the inference API to the directory containing this card and the adapter files.

```python
from hindi.inference import Transliterator

engine = Transliterator("weights/selected")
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

## References

| Topic | Sources |
|---|---|
| Model and data | [Gemma 3 Technical Report](https://arxiv.org/abs/2503.19786) · [Dakshina paper](https://aclanthology.org/2020.lrec-1.294/) · [Dataset documentation](https://github.com/google-research-datasets/dakshina) |
| Hindi and Indic transliteration | [Context-aware transliteration](https://aclanthology.org/2024.cl-2.2/) · [LIPI](https://aclanthology.org/2026.wat-1.2/) · [Aksharantar](https://aclanthology.org/2023.findings-emnlp.4/) · [Hindi back-transliteration](https://aclanthology.org/2025.indonlp-1.15/) |
| Shared model and adaptation | [LoRA](https://arxiv.org/abs/2106.09685) · [Multilingual translation with a shared model](https://aclanthology.org/Q17-1024/) |
| Task sampling | [Adaptive scheduling](https://arxiv.org/abs/1909.06434) · [Dynamic sampling](https://aclanthology.org/2020.acl-main.86/) · [MultiUAT](https://aclanthology.org/2021.emnlp-main.580/) |
| Learning schedules and replay | [Sockeye](https://arxiv.org/pdf/1712.05690#page=7) · [Self-generated replay](https://aclanthology.org/2024.naacl-long.10/) · [Adaptive memory replay](https://arxiv.org/abs/2404.12526) |
| Beam search and ranking | [GNMT](https://arxiv.org/pdf/1609.08144#page=12) · [Beam search and rescoring](https://aclanthology.org/D18-1342/) · [NEWS transliteration](https://aclanthology.org/W18-2410/) · [Phonetic reranking](https://aclanthology.org/P11-1041/) |
| Evaluation | [Model selection and selection bias](https://www.jmlr.org/papers/v11/cawley10a.html) |
