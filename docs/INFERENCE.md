# Inference guide

[Latency and GPU memory benchmark](LATENCY.md)

[Project overview](../README.md) · [Python API](../hindi/inference.py) · [Frozen coefficients](../hindi/weights.json)

## Decoding

```mermaid
flowchart TD
    A["Direction and text"] --> B["Gemma with the shared adapter"]
    B --> C{"Input level"}
    C -->|Sentence| D["Greedy generation by default or optional three beams"]
    C -->|Word| E["Generate five beams and remove duplicates"]
    E -->|Roman to Hindi| F["Add vowel-sign variants"]
    E -->|Hindi to Roman| G
    F --> G["Rank by sound, spelling and Gemma probability"]
    G --> I{"Optional spelling score?"}
    I -->|Yes| J["Add direction-specific spelling evidence"]
    I -->|No| H["Return the highest-scoring spelling"]
    J --> H
```

## Required files

The inference pipeline loads `google/gemma-3-1b-it` and one PEFT adapter. The adapter folder contains `adapter_config.json` and `adapter_model.safetensors`. The base model is gated and downloaded separately. The inference code ships with the coefficients and requires no dataset, reference answers, previous predictions or optimizer state.

Use Python 3.10+ with a CUDA GPU such as a T4. The loader uses FP16 on device 0. Run these commands from the project root.

```bash
python -m pip install -e .
hf auth login
python scripts/prepare_adapter.py ../Hindi_Gemma_adapter.zip
```

Skip login when HF_TOKEN is already available. The extraction script checks the SHA-256 digests of both adapter files and refuses to overwrite different files. If using a separately extracted model folder, skip extraction and pass its path directly.

## Python API

```python
from hindi.inference import Transliterator

engine = Transliterator("weights/selected")
print(engine.predict("namaste", "r2i", "word"))
print(engine.predict("मैं घर में हूँ।", "i2r", "sentence"))
```

Reuse the engine for subsequent requests. The adapter argument accepts a local PEFT directory or an accessible Hugging Face model ID. Omitting it selects original Gemma. Use a single token-like word in word mode. Choose sentence mode for phrases, punctuation-heavy chat and context-sensitive input. The model transliterates Hindi. It may paraphrase or change English fragments.

## Local web demo

```bash
python -m pip install -e '.[demo]'
python app.py
```

Open the local URL printed by Gradio. Set `GEMMA_ADAPTER` to override the default `weights/selected`. The app caps inputs at 500 characters. For a hosted deployment, use a CUDA runtime and store HF_TOKEN as a secret. The [demo notebook](../notebooks/04_demo.ipynb) also runs without Gradio. Both entry points require the project package.

## What happens to a request

1. [prompts.py](../hindi/prompts.py) specifies source script, target script and input level. Sentence prompts request context-aware resolution. The chat template adds the assistant prefix.
2. [model.py](../hindi/model.py) runs generation without sampling or gradients, with a maximum of 256 new tokens. Sentences and original Gemma return the single greedy continuation. The fine-tuned model retains five beams for words.
3. [ranking.py](../hindi/ranking.py) normalizes and deduplicates beams, retaining the first original rank. Roman → Hindi also proposes a single matra edit per candidate, including vowel-length changes. Directly generated spellings take priority over duplicates.
4. [phonetics.py](../hindi/phonetics.py) compares consonant sequences and two approximate Roman spellings, with and without internal implicit vowels. A shorter spelling collapses repeated vowels. These heuristics can conflate distinct names or vowel lengths.
5. The same adapted Gemma scores each proposed answer in the forward direction. Teacher forcing here means reading candidate token probabilities with gradients off. Only assistant tokens, including the turn ending, contribute. The highest-scoring candidate wins. Ties keep insertion order.

### Frozen word score

```text
score = consonant_weight × consonant_similarity
      + literal_weight × literal_similarity
      + short_weight × short_vowel_similarity
      + exact_weight × simplified_exact_match
      + 0.1 × sum_log_probability / token_count ** length_exponent
      - 0.15 × zero_based_beam_rank
      - expansion_penalty
```

| Direction | Consonant | Literal | Short | Exact | Length exponent | Penalty for new spellings |
|---|---:|---:|---:|---:|---:|---:|
| Roman → Hindi | 0.5 | 2 | 2 | 0 | 0 | 0.65 |
| Hindi → Roman | 0.5 | 0 | 1 | 0.25 | 0.5 | No expansion |

Simplified exact match compares the source and proposed output after phonetic normalization. It never looks at a dataset reference.

## Troubleshooting

| Symptom | Check |
|---|---|
| Access denied while loading Gemma | Confirm model access and authentication belong to the same account. |
| Missing adapter config | Point to the directory directly containing both PEFT files. |
| GPU runs out of memory | Close other model instances and run one input at a time. |
| Output differs from the adapter alone | Use the project’s inference API so word requests include expansion and reranking. |
| Incorrect username or inflection | Inspect the full output before use. The model does not guarantee identifier or meaning preservation. |

## Sentence decoding experiment

On the same [500 held-out Hindi development pairs](../results/sentence_validation.json), three-beam generation returned the highest-ranked sentence for each input. All values are percentages. Lower is better.

| Direction | Greedy WER | Three-beam WER | Greedy CER | Three-beam CER |
|---|---:|---:|---:|---:|
| Roman → Hindi | 28.451 | 26.939 | 18.100 | 17.054 |
| Hindi → Roman | 33.830 | 33.550 | 13.291 | 12.638 |

The largest change was a 1.512 percentage point reduction in Roman → Hindi WER. The reverse direction improved by 0.280 points. These aggregate scores do not establish statistical significance or latency cost. Greedy decoding remains the default used for the official test comparison. Word ranking is unchanged.

```bash
python -m hindi.inference "main ghar mein hoon" --direction r2i --level sentence --sentence-beams 3 --adapter chiruuuu/gemma-3-1b-hindi-transliteration
```

## Optional spelling score for words

Use the repository version containing the spelling experiment. Keep vowel-sign expansion enabled for the [validation comparison](BENCHMARKS.md#optional-word-spelling-experiment).

```bash
python -m hindi.inference "घर" --direction i2r --level word --spelling --adapter chiruuuu/gemma-3-1b-hindi-transliteration
```

The equivalent Python option is `Transliterator(adapter, spelling=True)`. Omit it to reproduce the published decoder. The hosted Space checkbox controls a separate experiment for Roman inputs.
