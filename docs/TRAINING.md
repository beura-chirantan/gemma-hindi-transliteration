# Training and data

[Preprocessing](PREPROCESSING.md) · [Overview](../README.md) · [Notebook](../notebooks/01_training.ipynb) · [Runner](../hindi/train.py)

## Data splits and targets

```mermaid
flowchart TD
    W["Word training data"] --> R["Roman to Hindi · keep variants"]
    W --> H["Hindi to Roman · choose most frequent spelling"]
    S["Sentence dev pairs"] --> G["Group related pairs before splitting"]
    G --> T["4,500 pairs · keep full context"]
    G --> V["500 pairs · validation only"]
    R --> A["One shared adapter"]
    H --> A
    T --> A
```

## Prepare the data

Download [Dakshina v1.0](https://github.com/google-research-datasets/dakshina) from its official distribution. Extract the archive and point DAKSHINA_ROOT at the folder containing `hi/`. The code expects these relative names.

```text
hi/lexicons/hi.translit.sampled.{train,dev,test}.tsv
hi/romanized/hi.romanized.rejoined.{dev,test}.{native,roman}.txt
```

[Data preparation](../hindi/data.py) trains on the word train split and validates on the word dev split. It reads the separate sentence dev files, groups connected normalized source variants, then shuffles groups with seed 42. This gives 4,500 training pairs and 500 validation pairs. The combined rejoined TSV is ignored because it also contains test material. Only the evaluation entry point requests the test splits.

The joint warm-up uses a 1,024-token budget per update. Each Hindi word has equal sampling mass during joint warm-up. Roman spellings contribute proportionally to their annotation counts within a Hindi word. The reverse direction targets the most frequent spelling, breaking ties lexically. The full coverage schedule enumerates normalized word pairs in Roman → Hindi and one selected target per Hindi word in Hindi → Roman. It adds both directions of each training sentence. This creates 78,204 examples before directional resampling.

## Training configuration

[Training defaults](../hindi/training/config.py) collects the seeds, LoRA settings, batch limits, learning rates and validation thresholds. [Stage orchestration](../hindi/training/stages.py) creates the training windows and tracks the selected adapter. [Sampling policy](../hindi/training/policy.py) chooses the next data mix. Changing these defaults creates a new experiment.

## Run the stages

| Stage | What happens | Recorded checkpoint |
|---|---|---|
| Joint warm-up (`joint`) | Train one adapter in both directions with equal sampling probability. Sentences account for 25% of draws. | Step 256 |
| Full data coverage (`coverage`) | Make one pass over all prepared examples with a batch size of 32 and cosine learning-rate decay. | Step 2,444 |
| Loss-based learning-rate adjustment (`loss_schedule`) | Reduce the learning rate when validation loss stalls. Use word accuracy for early stopping. | Checkpoint 3,444 |
| Adaptive directional balancing (`adaptive_balance`) | Adjust the sampling mix based on progress in the weaker direction. Use validation accuracy to schedule the learning rate. | Continuation step 7,332 |
| LoRA expansion (`expand_lora`) | Keep the trained attention adapter and add LoRA to the gate, up and down projections of the feed-forward layers. Train for up to one epoch. | Continuation step 2,000 |

Use a CUDA runtime with access to Gemma. Install the package as described in the [inference guide](INFERENCE.md). No existing adapter is needed for joint training.

```bash
export DAKSHINA_ROOT=/path/to/dakshina_dataset_v1.0
python -m hindi.train joint "$DAKSHINA_ROOT" runs/training
python -m hindi.train coverage "$DAKSHINA_ROOT" runs/training
python -m hindi.train loss_schedule "$DAKSHINA_ROOT" runs/training
python -m hindi.train adaptive_balance "$DAKSHINA_ROOT" runs/training
python -m hindi.train expand_lora "$DAKSHINA_ROOT" runs/training
```

Each command runs in its own process. A completed stage writes `selected/` and `selection.json` under its stage directory. The next stage reads those paths. To resume after a completed stage, run the next command. The cleaned runner supports stage boundaries only. Interrupted stages need a restart. Move an incomplete output directory aside before retrying. Original optimizer snapshots remain outside the repository.

The final stage extends the selected attention adapter to the feed-forward layers. Fine-tuned Gemma uses the resulting shared adapter for both directions. Step counters are local to each continuation.

## Adaptive sampling

At each validation check, the controller compares word accuracy across both directions. The direction with lower accuracy is the weaker direction. The flowchart shows how the controller selects the next training mix during normal training.

```mermaid
flowchart TD
    A["Validate both directions"] --> B{"Is the word accuracy gap<br/>at most 3 percentage points?"}
    B -->|Yes| C["Keep the original joint batches"]
    B -->|No| D["Compare the weaker direction with its previous check<br/>Higher word accuracy<br/>Lower validation loss<br/>Lower word character error rate (CER)"]
    D --> E{"Did at least two of these three signals improve?"}
    E -->|Yes| C
    E -->|No| F["Increase the weaker direction’s share<br/>of the next training window"]
```

The [sampling policy](../hindi/training/policy.py) counts a loss decrease greater than 0.0001 and a word CER decrease greater than 0.01 percentage points as improvements. The next window runs only if training continues.

## Implementation details

- [Engine](../hindi/training/engine.py) trains rank-16 LoRA with alpha 32 and dropout 0.05 on query, key, value and output projections. Expansion copies attention weights into the larger adapter. Base parameters remain frozen. AdamW updates use assistant-only token loss, mixed precision and gradient clipping at 1.0.
- [Batches](../hindi/training/batches.py) limit an update to 32 examples after warm-up. Microbatches contain up to eight examples with a padded budget of 512 tokens, allowing an oversized single example. The LoRA expansion stage groups words and sentences separately with equal token weights.
- [Policy](../hindi/training/policy.py) starts adaptive stages at 5e-5. The loss-based schedule halves the rate after two stale loss checks and stops after five stale accuracy checks. Directional balancing and LoRA expansion halve it every two stale accuracy checks and stop after ten, with a floor of 1e-6.
- [Stages](../hindi/training/stages.py) use fixed validation samples every 500 updates and at epoch boundaries. Joint sampling continues for a gap up to three points or improvement on at least two of accuracy, loss and word CER in the weaker direction. Otherwise increase the weaker share to 55% or 60%, up to 70% during the loss-based stage. A separate checkpoint safeguard handles accuracy drops greater than five percentage points.
- Final selection compares the sample winner with its parent on full validation. Mean accuracy leads, then the weaker direction and mean sentence WER. Reject regressions exceeding five accuracy points or two sentence error points in either direction.
