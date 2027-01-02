# Hindi transliteration with Gemma 3 1B

The fine-tuned model converts Romanized Hindi to Devanagari and back. Both directions share one adapter trained with low-rank adaptation (LoRA). The prompt specifies the source script, target script and input level.

**[Try the Hugging Face Space](https://huggingface.co/spaces/chiruuuu/gemma-hindi-transliteration)** · [Colab fallback](https://colab.research.google.com/github/beura-chirantan/gemma-hindi-transliteration/blob/submission-ready/notebooks/04_demo.ipynb) · [Hugging Face model](https://huggingface.co/chiruuuu/gemma-3-1b-hindi-transliteration)

In the Space, try `main ghar mein hoon` in Roman → Hindi sentence mode. Leave the experimental checkbox off to use the reported test settings.

If ZeroGPU quota is unavailable, open Colab, select a T4 GPU and run all cells with a Hugging Face read token authorized for Gemma. The notebook downloads the adapter automatically.

[Preprocessing](docs/PREPROCESSING.md) · [Training](docs/TRAINING.md) · [Inference](docs/INFERENCE.md) · [Evaluation](docs/EVALUATION.md) · [Model card](docs/MODEL_CARD.md) · [Demo](notebooks/04_demo.ipynb)

**Start without a GPU.** Open the [preprocessing walkthrough](notebooks/00_preprocessing.ipynb) to see the inputs, transformations and split checks. Its worked examples run with Python alone.

## Dakshina Hindi test results

| Direction | System | Word accuracy | Word CER | Sentence WER | Sentence CER |
|---|---|---:|---:|---:|---:|
| Roman → Hindi | Original Gemma | 6.15% | 93.79% | 94.74% | 82.04% |
| Roman → Hindi | **Fine-tuned Gemma** | **43.40%** | **19.58%** | **29.60%** | **18.92%** |
| Hindi → Roman | Original Gemma | 13.68% | 56.73% | 84.53% | 59.60% |
| Hindi → Roman | **Fine-tuned Gemma** | **69.76%** | **7.36%** | **36.64%** | **15.08%** |

The test includes 4,442 Roman inputs, 2,500 Devanagari inputs and 5,000 sentence pairs evaluated in both directions. The word gains of 37.26 and 56.08 percentage points include both fine-tuning and decoding changes. Both systems use greedy decoding for sentences. [Full comparison CSV](results/comparison.csv)

Word accuracy accepts any listed reference. Scoring normalizes Unicode to NFC, ignores case, collapses whitespace and preserves punctuation. Lower character error rate (CER) and word error rate (WER) indicate better performance.

![Original and fine-tuned test results by direction](results/test.svg)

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

A separate speed experiment skipped additional vowel signs for Roman words. Median T4 latency fell from 504 to 428 ms with unchanged validation accuracy. The spelling experiment kept vowel-sign expansion enabled.

[Validation accuracy, error analysis and inference speed](docs/BENCHMARKS.md)

## Repository guide

| Task | Notebook | Source |
|---|---|---|
| Prepare the data | [00 Preprocessing](notebooks/00_preprocessing.ipynb) | [Transformations](hindi/data.py) · [Split checks](hindi/preprocessing.py) |
| Fine-tune the adapter | [01 Training](notebooks/01_training.ipynb) | [Training stages](hindi/train.py) · [Sampling policy](hindi/training/policy.py) |
| Compare both models | [02 Evaluation](notebooks/02_evaluation.ipynb) | [Evaluation](hindi/evaluate.py) · [Metrics](hindi/metrics.py) |
| Evaluate informal Hindi | [03 Chat examples](notebooks/03_real_chats.ipynb) | [Chat checks](hindi/chats.py) · [Inputs](hindi/probes.json) |
| Run inference | [04 Demo](notebooks/04_demo.ipynb) | [Inference](hindi/inference.py) · [Ranking](hindi/ranking.py) · [Gradio app](app.py) |

## Data preprocessing

| Input | Processing | Training output |
|---|---|---|
| Hindi lexicon train | Normalize Unicode, case and spacing, preserve punctuation and sum duplicate pair counts | 44,204 Roman-to-Hindi pairs and 25,000 Hindi-to-Roman targets |
| Paired sentence development files | Check alignment and group pairs sharing either normalized side before splitting. Preserve the original sentence text. | 4,500 pairs for training and 500 held out for validation |

For **नहीं**, the training lexicon records `nahi` twice and `nahin` five times. Both spellings are valid inputs. During warm-up their relative weights are 2/7 and 5/7. In the reverse direction the training target is `nahin`. Evaluation accepts every spelling listed for that source in the evaluation split.

The loader skips the combined sentence file containing test data. To check the counts and sentence overlap on an extracted dataset, run `python -m hindi.preprocessing /path/to/dakshina_dataset_v1.0`. [Input files and expected counts](docs/PREPROCESSING.md)

## Methodology

```mermaid
flowchart TD
    base["Load Gemma 3 1B IT and its tokenizer"] --> data["Prepare Dakshina Hindi words and sentences"]
    data --> words["Normalize word pairs and weight spelling variants"]
    data --> pairs["Align sentences and split related pairs together"]
    words --> design["Assess fine-tuning options under the GPU budget"]
    pairs --> design
    design --> adapter["Freeze Gemma and add one shared LoRA adapter"]
    adapter --> joint["Train jointly in both directions"]
    joint --> balance["Adjust the training mix using validation scores"]
    balance --> expand["Extend LoRA from attention to feed-forward layers"]
    expand --> select["Select the checkpoint on full validation"]
    select --> word["Words · Generate five beams"]
    word --> rank["Rank spelling variants with phonetic features and Gemma scores"]
    select --> sentence["Sentences · Decode greedily with full context"]
    rank --> freeze["Freeze the adapter and decoding settings"]
    sentence --> freeze
    freeze --> test["Compare with original Gemma on held-out test data"]
    test --> chats["Evaluate informal Hindi messages"]
    chats --> demo["Run the interactive demo"]
```

### Fine-tuning

- **Adapter design.** The design review considered full fine-tuning, sequential training, separate adapters and joint training. A shared rank-16 LoRA adapter limits trainable parameters and handles both directions through a script-specific prompt.
- **Joint training.** Warm-up samples both directions equally, followed by a full pass over the prepared examples.
- **Adaptive balancing.** Validation checks track accuracy, loss and character error rate in each direction. When the weaker direction stalls and the accuracy gap exceeds three points, the sampler increases its share. Learning-rate reduction and early stopping limit further updates on a plateau.
- **Checkpoint selection.** Training continues with LoRA on both attention and feed-forward projections. Full validation ranks checkpoints by mean word accuracy across directions, with limits on directional and sentence-level regressions.

### Decoding and evaluation

[Word decoding ablation](docs/DECODING.md) compares individual scoring features on 6,821 validation inputs.

For words, five-beam search produces candidate spellings. Roman-to-Hindi decoding also proposes single vowel-sign edits. A combination of spelling similarity, beam rank and Gemma’s own token probabilities selects **one answer**. Scoring weights are fitted on development data only.

For sentences, the prompt supplies the entire message so Gemma can use neighboring words to resolve ambiguity. Both models use greedy sentence decoding. The [evaluation protocol](docs/EVALUATION.md) covers the shared test inputs, references and metrics.

## Quick start

Use Python 3.10 or newer, a CUDA GPU and an account with access to [Gemma 3 1B IT](https://huggingface.co/google/gemma-3-1b-it). From the repository root, install the package and authenticate. Skip login if HF_TOKEN is already set.

```bash
python -m pip install -e .
hf auth login
export GEMMA_ADAPTER=chiruuuu/gemma-3-1b-hindi-transliteration
python -m hindi.inference "namaste" --direction r2i --level word --adapter "$GEMMA_ADAPTER"
python -m hindi.inference "मैं घर में हूँ।" --direction i2r --level sentence --adapter "$GEMMA_ADAPTER"
```

The [inference guide](docs/INFERENCE.md) covers the Python API, loading a model repository directly and running the Gradio demo.

## Informal Hindi · Common errors and next steps

On 15 pairs of authored messages, the model generally preserved digits and punctuation. Abbreviations, ambiguous vowels and mixed-script handles were less reliable. In `kl mil rhe h kya bro, 5 bje?`, the fine-tuned model produced **कल मिल रहे हैं क्या ब्रॉ, 5 बोए?** The intended time expression was **5 बजे**.

Shortened chat spellings omit cues present in clean Dakshina text. A follow-up evaluation could vary one abbreviation at a time and test whether protecting handles preserves identifiers. Further training would require consented, anonymized chat pairs reviewed by Hindi speakers, with separate speakers across splits and a clean-data comparison. [Chat results](results/summary.json)

## Reproducibility and AI assistance

[Training defaults](hindi/training/config.py) · [Archive replay requirements](docs/DECODING.md#verify-an-archived-run) · [CPU checks](.github/workflows/checks.yml)

The packaged training stages have not been rerun end to end from scratch. The [evaluation notes](docs/EVALUATION.md#two-greedy-validation-runs) distinguish the two greedy sentence validation runs.

The results come from Kaggle and Colab runs. Offline rescoring verified all 16 test metrics. The packaged code has passed CPU tests. On a fresh Colab Tesla T4 runtime, the packaged adapter and inference code generated five outputs in the expected scripts across both directions and input levels. This check verified execution. The test metrics above measure accuracy. Run `python -m unittest discover -v` from the project root.

ChatGPT and Codex assisted with data preparation, training and checkpoint code, decoding, evaluation, notebooks, tests, the demo, research summaries and documentation. They also drafted the informal chat examples and review. The chat examples were excluded from training.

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
