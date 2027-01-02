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
