# Dakshina Hindi preprocessing

[Run the walkthrough](../notebooks/00_preprocessing.ipynb) · [Data transformations](../hindi/data.py) · [Split checks](../hindi/preprocessing.py) · [Tests](../tests/test_data.py)

The training runner calls `prepare()` to build examples in memory. Raw files stay unchanged. The notebook starts with small examples and needs only Python. To inspect a full [Dakshina](https://github.com/google-research-datasets/dakshina) download, run the following from the repository root.

```bash
export DAKSHINA_ROOT=/path/to/dakshina_dataset_v1.0
python -m hindi.preprocessing "$DAKSHINA_ROOT"
```

## Input files

| Relative path under `hi/` | Use |
|---|---|
| `lexicons/hi.translit.sampled.train.tsv` | Training word pairs and annotation counts |
| `lexicons/hi.translit.sampled.dev.tsv` | Validation references |
| `romanized/hi.romanized.rejoined.dev.native.txt` | Devanagari sentences |
| `romanized/hi.romanized.rejoined.dev.roman.txt` | Romanized sentences in matching line order |

The training path reads only these four files. It ignores the combined sentence TSV because it includes test material. The separate `final_test()` loader supplies the official test sets during evaluation.

## Word processing

1. `_words()` reads the two spellings and annotation count. `norm()` applies Unicode NFC, lowercases text and collapses whitespace. Punctuation stays intact.
2. Empty spellings and nonpositive counts raise errors. Counts for identical normalized pairs are summed within each split.
3. `word_pool()` creates direction-specific targets. During warm-up each Devanagari word has equal total sampling weight. Within that word, the Roman variants share its weight according to annotation counts. For the reverse direction, ties for the highest count are resolved in lexical order.
4. `evaluation()` groups all distinct targets by normalized source within the evaluation split. Any listed spelling can earn exact match.

For example, the Hindi training lexicon contains the following entries.

| Hindi | Roman | Count | Share within नहीं during Roman-input warm-up |
|---|---|---:|---:|
| नहीं | nahi | 2 | 2/7 |
| नहीं | nahin | 5 | 5/7 |

Both Roman inputs map to नहीं. The reverse training target is `nahin`. These counts describe annotations in the training lexicon. They do not estimate chat usage.

## Sentence processing

`_sentences()` checks matching line counts and rejects blank lines. It keeps the original sentence text, including case and punctuation. Normalization supplies grouping keys and evaluation comparisons.

`split_dev()` links sentence pairs sharing a normalized Roman or Devanagari side, including indirect matches. It shuffles whole groups with seed 42 and reserves about 10% for validation. Both directions are generated after splitting. The inspection command checks for shared normalized sentence sources on each side.

## Recorded training and validation sizes

| Data | Training | Validation |
|---|---:|---:|
| Roman → Hindi words | 44,204 pairs | 4,321 inputs |
| Hindi → Roman words | 25,000 targets | 2,500 inputs |
| Sentence pairs | 4,500 | 500 |

The [coverage schedule](../hindi/training/batches.py) includes each prepared word example once and each sentence pair twice, giving **78,204 training examples** before directional resampling. The validation set has 7,821 directional examples. Actual sampling changes during [adaptive training](TRAINING.md).
