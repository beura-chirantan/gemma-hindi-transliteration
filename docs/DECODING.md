# Which word decoding features help?

The same adapter generated five beams for each of 4,321 Roman and 2,500 Devanagari development inputs. Each comparison removes one feature group while keeping all other coefficients fixed. The first row simply returns the highest-ranked original beam. Each input receives one answer.

| Decoder | Roman → Hindi accuracy | Hindi → Roman accuracy |
|---|---:|---:|
| First beam | 36.38% | 64.16% |
| Without consonant similarity | 43.23% | 68.84% |
| Without vowel-sensitive spelling features | 36.66% | 64.36% |
| Without the extra Gemma probability score | 42.54% | 68.20% |
| Without beam rank penalty | 42.37% | 66.88% |
| Without extra vowel-sign candidates | 43.39% | N/A |
| **Full decoder** | **43.39%** | **69.16%** |

**Spelling similarity mattered most.** Removing the literal, shortened-vowel and simplified exact-match features together cost 291 correct Roman → Hindi answers and 120 Hindi → Roman answers. These features also capture letter order and consonants, so the experiment cannot isolate vowel length alone.

**Generating more spellings had a smaller effect.** Removing single matra edits reduced Roman → Hindi candidate scores from 67,821 to 20,561. One prediction became correct and one became incorrect. Word CER increased from 19.159% to 19.168%. This suggests a lower-cost configuration worth timing on GPU. The 69.7% reduction measures candidate count only. Hindi → Roman never expands candidates.

These are diagnostic results on the development split used to select coefficients. Effects can interact and should not be added together. The released model and official test results are unchanged.

## Reproduction

[Full metrics and paired prediction changes](../results/word_ablation.csv) · [Replay code](../hindi/ablation.py)

The replay uses two archived development caches that are separate from the source repository. With those caches available, run the following from the project root.

```bash
python -m hindi.ablation top5.zip v7_validation.zip
```

The script checks the candidate index and full decoder counts. Each CSV row reports how often the full decoder corrected an error or lost a correct prediction relative to that row.

## Additional spelling feature

The [optional spelling score](BENCHMARKS.md#optional-word-spelling-experiment) adds direction-specific evidence to the full decoder above. It reuses existing candidates and likelihoods. See the [inference example](INFERENCE.md#optional-spelling-score-for-words).
