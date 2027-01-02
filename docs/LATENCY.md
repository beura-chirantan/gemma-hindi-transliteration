# Inference latency on a Tesla T4

[Benchmark notebook](../notebooks/05_latency.ipynb) · [Individual measurements](../results/latency_report.json)

The Kaggle run measured 120 warm, single-request predictions on one T4. Each configuration processed 12 distinct words or six distinct sentences twice. The order of paired configurations alternated. CUDA synchronization surrounded each timed call. Timing excludes startup, network transfers and the Space queue.

| Input | Decoder | Median ms | P95 ms | Requests/s | Peak allocated MiB |
|---|---|---:|---:|---:|---:|
| Roman → Hindi word | Published | 503.64 | 742.60 | 1.895 | 2111.6 |
| Roman → Hindi word | Skip matra expansion | 428.17 | 507.39 | 2.427 | 2046.6 |
| Hindi → Roman word | Published | 424.74 | 502.63 | 2.450 | 2046.6 |
| Roman → Hindi sentence | Greedy | 433.63 | 489.14 | 2.420 | 1978.5 |
| Roman → Hindi sentence | Three beams | 464.78 | 498.81 | 2.212 | 1989.7 |
| Hindi → Roman sentence | Greedy | 442.63 | 642.61 | 2.145 | 1977.4 |
| Hindi → Roman sentence | Three beams | 487.81 | 678.87 | 1.977 | 1989.1 |

Skipping extra vowel-sign candidates reduced median word latency by 15.0%. All 12 Roman words produced identical answers across configurations. Three-beam decoding increased median sentence latency by 7.2% for Roman input and 10.2% for Devanagari input. Only one of the 12 distinct sentence inputs changed output, adding a final danda.

The sample measures execution speed on short examples. It cannot establish accuracy or typical hosted response time. With 12 timings per sentence configuration, nearest-rank P95 equals the maximum. Repeat on a larger length-stratified sample before drawing conclusions about tail latency.
