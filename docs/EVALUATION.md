# Evaluation protocol

[Results](../results/comparison.csv) · [Metric implementation](../hindi/metrics.py) · [Notebook](../notebooks/02_evaluation.ipynb)

## Evaluation workflow

```mermaid
flowchart TD
    A["Official Dakshina Hindi test dataset"] --> B["Original Gemma 3 1B"]
    A --> C["Fine-tuned Gemma 3 1B"]
    B --> D["Original model predictions"]
    C --> E["Fine-tuned model predictions"]
    D --> F["Compare each model’s predictions with the same ground truth"]
    E --> F
    F --> G["Word-level evaluation"]
    F --> H["Sentence-level evaluation"]
    G --> I["Exact-match accuracy and CER"]
    H --> J["WER and CER"]
    I --> K["Compare final results for each direction"]
    J --> K
```

## Data boundaries

Word validation contains 4,321 Roman and 2,500 Devanagari inputs. The sentence validation split has 500 pairs from dev. The final test split contains 4,442 Roman and 2,500 Devanagari word inputs plus 5,000 sentence pairs. This makes 16,942 scored rows. Repeated sentence sources share one generated prediction while retaining each aligned reference in scoring.

Only development data was used to fit the decoding coefficients. The adapter and decoding settings were fixed before testing. Both models received the same test inputs and were scored against the same references.

## Metrics

Both predictions and references use Unicode NFC, lowercase and whitespace collapse. Punctuation is retained. Normalization for scoring does not rewrite the sentence prompt. The word lexicon itself is normalized during loading.

- **Exact match** counts a word as correct if it matches any listed reference.
- **Word CER** takes the minimum character edit distance divided by that reference's length across valid spellings, then averages the resulting rates across words.
- **Sentence CER** divides total character edits by total reference characters. Spaces count.
- **Sentence WER** uses whitespace-separated tokens and divides total word edits by total reference tokens.

All values are percentages. Error rates can exceed 100% when insertions are frequent. The CSV stores improvement in percentage points, oriented so positive values indicate better performance.

## Reproduce model evaluation

Follow the [data setup](TRAINING.md) and [model setup](INFERENCE.md). Run these commands separately to release GPU memory. Each creates a new folder containing metrics and per-example predictions. Use fresh output paths.

```bash
python -m hindi.evaluate "$DAKSHINA_ROOT" runs/original
python -m hindi.evaluate "$DAKSHINA_ROOT" runs/fine_tuned --adapter weights/selected
python -m hindi.chats weights/selected runs/chats.json
```

For words, original Gemma uses greedy decoding. Fine-tuned Gemma uses five-beam search and reranking. The word scores therefore reflect both fine-tuning and decoding changes. Both systems use greedy sentence generation. The chat command runs the same model with its adapter enabled and disabled. [Recorded chat outputs](../results/predictions.json) · [Development and test metrics](../results/validation_vs_test.json)

## Interpreting the optional results

The [spelling replay](BENCHMARKS.md#optional-word-spelling-experiment) uses saved validation candidates. The [sentence experiment](INFERENCE.md#sentence-decoding-experiment) uses the held-out development pairs. Both leave the official test predictions unchanged. The five folds measure coefficient stability on previously explored data.

### Two greedy validation runs

The [checkpoint report](../results/validation_vs_test.json) records sentence WER of 27.51% for Roman → Hindi and 35.16% for Hindi → Roman. The [separate beam comparison](../results/sentence_validation.json) records greedy WER of 28.45% and 33.83%. The available records do not establish the cause of the difference. Use only the paired greedy and three-beam scores from the latter run when measuring the decoding change. The official test table uses the frozen checkpoint predictions.
