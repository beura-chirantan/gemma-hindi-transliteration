# Decoding quality and speed

[Official test comparison](../README.md#dakshina-hindi-test-results) · [Word validation](../results/word_ablation.csv) · [Sentence validation](../results/sentence_validation.json) · [Timing protocol](LATENCY.md)

These experiments reuse the same adapter. Quality comes from validation data. Median latency comes from separate short inputs on a warm Tesla T4, batch size one.

| Input | Change | Validation metric | Default → optional | Median latency |
|---|---|---|---:|---:|
| Roman → Hindi words | Skip extra vowel signs | Accuracy ↑ | 43.393% → 43.393% | 504 → 428 ms |
| Roman → Hindi sentences | Three beams | WER ↓ | 28.451% → 26.939% | 434 → 465 ms |
| Hindi → Roman sentences | Three beams | WER ↓ | 33.830% → 33.550% | 443 → 488 ms |

The Space checkbox changes only Roman input. The third row is a separate experiment. The published test evaluation keeps vowel-sign expansion and greedy sentence decoding.

## Which word errors does ranking correct?

Each row compares the first beam with the full decoder on the same validation inputs. A correction changes a wrong prediction to any accepted spelling. A regression loses a previously correct answer.

| Direction | Inputs | First beam correct | Corrections | Regressions | Final correct |
|---|---:|---:|---:|---:|---:|
| Roman → Hindi | 4,321 | 1,572 | +457 | −154 | 1,875 |
| Hindi → Roman | 2,500 | 1,604 | +222 | −97 | 1,729 |

Skipping vowel-sign expansion exchanged one correct Roman → Hindi answer for another. Word CER rose slightly from 19.159% to 19.168%. The main benefit was a 15% reduction in median latency.

The sentence comparison uses 500 paired inputs. Three beams reduced WER more for Roman input, at a cost of about 31 ms per short sentence. The timing sample covers only six distinct sentences and 12 distinct words per direction, each repeated twice. It excludes hosted queue time.

## Optional word spelling experiment

Use `--spelling` with `python -m hindi.inference` and an adapter in word mode, or pass `spelling=True` to `Transliterator`. Leave candidate expansion enabled. The feature reorders existing Gemma candidates without another model call. It is off by default and has no effect on sentences.

Roman input rewards explicit letter pairs such as **gh** when the candidate contains **घ**. This check ignores position, so a match elsewhere in a long word can mislead it. For Devanagari input, the decoder renders a more detailed Roman spelling and compares normalized edit similarity. For example, the new feature distinguishes *ghar* from *gar* for घर.

| Validation direction | Correct before → after | Accuracy | Word CER | Fixed | Regressed |
|---|---:|---:|---:|---:|---:|
| Roman → Hindi | 1,875 → 1,880 of 4,321 | 43.39% → 43.51% | 19.16% → 19.09% | 7 | 2 |
| Hindi → Roman | 1,729 → 1,753 of 2,500 | 69.16% → 70.12% | 7.15% → 6.84% | 85 | 61 |

Run `python -m hindi.spelling_audit BEAMS_ZIP VALIDATION_ZIP` with the archived development candidates and likelihoods described in [decoding](DECODING.md). SHA-256 of each source assigns five folds. Each four-fold subset selected the same additive weight by exact match (1.0 for Roman input, 1.5 for Devanagari). Net gains on the remaining folds were +1 each and +3, +5, +8, +4, +4 respectively. Feature design and earlier calibration used this development set, so the folds check weight stability only. The published test scores exclude this experiment.

### Research context

- [English-Hindi Transliteration using Multiple Similarity Metrics](https://aclanthology.org/L10-1480/) describes cross-script character mappings and spelling similarity.
- [Statistical Machine Transliteration Baselines for NEWS 2018](https://aclanthology.org/W18-2410/) reranks hypotheses from multiple systems. Here a single Gemma adapter supplies all beams.
- [Supervised Grapheme-to-Phoneme Conversion of Orthographic Schwas in Hindi and Punjabi](https://aclanthology.org/2020.acl-main.696/) explains why implicit vowels complicate pronunciation. The current rule uses a simple spelling approximation.

The mappings, weights and measured changes above are specific to this project.
