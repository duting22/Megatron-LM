# Dynamic Context Parallel Benchmark

This example compares regular DP-balanced packed-sequence training against
Dynamic Context Parallelism (DCP) on the same variable-length mock SFT workload.

The script reuses the normal Megatron-LM training stack:

- `pretrain_gpt.py` builds and trains the GPT model.
- `MockSFTDataset` creates THD-format variable-length samples.
- `DefaultDynamicCPScheduler` is enabled only for the DCP run.

No model class or custom dataset class is introduced by this example.

## Run

From the Megatron-LM repository root:

```bash
GPUS_PER_NODE=8 bash examples/dynamic_context_parallel/benchmark_dcp.sh
```

The default topology is `TP=1, CP=4, PP=1`, so the default run expects eight
GPUs and uses data parallel size two. By default the script sets
`GLOBAL_BATCH_SIZE=MICRO_BATCH_SIZE * DP_SIZE`, which gives one Megatron
microbatch per iteration. Keep that relationship when overriding batch sizes;
the current DCP dataloader scheduler consumes a full global batch before
entering the pipeline scheduler. This mock THD workload also keeps
`MICRO_BATCH_SIZE=1` because the baseline packed-sequence dataloader uses
PyTorch default collation, which cannot stack variable-length samples.

The script runs two jobs:

1. Baseline packed sequence training:

   ```text
   --sequence-packing-scheduler dp_balanced
   --context-parallel-size 4
   ```

2. Dynamic CP training:

   ```text
   --dynamic-context-parallel
   --sequence-packing-scheduler default_dynamic_cp
   --context-parallel-size 4
   ```

Both runs use the same model, batch size, sequence distribution, and
`--max-seqlen-per-dp-cp-rank`. The script also sets
`--moe-token-dispatcher-type alltoall`, which Megatron-Core currently requires
when sequence packing is enabled. It sets `--num-workers 0` by default to keep
mock SFT collation in the main process for this variable-length THD workload.

## What Makes DCP Useful Here

The mock dataset draws sequence lengths from a lognormal distribution:

```json
{"mode":"distribution","type":"lognormal","format":"thd","min_seq_len":128,"max_seq_len":8192,"mean_seq_len":1024,"lognormal_sigma":1.5}
```

With the default `--max-seqlen-per-dp-cp-rank 2048`, DCP can assign different
local CP sizes:

- Short samples up to 2048 tokens can use one rank.
- Medium samples up to 4096 tokens can use two ranks.
- Long samples up to 8192 tokens can use four ranks.

The baseline keeps the full fixed CP size for the packed workload. DCP can
spread short samples over the DPxCP domain instead of making every sample occupy
the full CP group.

## Output

At the end, the script prints:

```text
=== Dynamic CP benchmark summary ===
Average iteration time excludes the first 5 logged iterations.
Baseline dp_balanced: ...
Dynamic CP:           ...
Speedup:              ...
```

It parses Megatron-LM's regular training log line:

```text
elapsed time per iteration (ms): ...
```

Logs and TensorBoard output are written under `dcp_benchmark_output/` by
default.

## Useful Overrides

Use a larger model:

```bash
NUM_LAYERS=32 HIDDEN_SIZE=4096 FFN_HIDDEN_SIZE=16384 NUM_ATTENTION_HEADS=32 \
GPUS_PER_NODE=8 bash examples/dynamic_context_parallel/benchmark_dcp.sh
```

Use a more skewed long/short distribution:

```bash
SFT_DATASET_JSON='{"mode":"distribution","type":"lognormal","format":"thd","min_seq_len":128,"max_seq_len":8192,"mean_seq_len":768,"lognormal_sigma":1.8}' \
GPUS_PER_NODE=8 bash examples/dynamic_context_parallel/benchmark_dcp.sh
```

Use exact sequence lengths from a CSV:

```bash
SFT_DATASET_JSON='{"mode":"file","format":"thd","path":"/path/to/lengths.csv"}' \
GPUS_PER_NODE=8 bash examples/dynamic_context_parallel/benchmark_dcp.sh
```

Reduce the runtime:

```bash
TRAIN_ITERS=12 WARMUP_ITERS=3 GPUS_PER_NODE=8 \
bash examples/dynamic_context_parallel/benchmark_dcp.sh
```

Use a specific Python interpreter:

```bash
PYTHON=/opt/venv/bin/python GPUS_PER_NODE=8 \
bash examples/dynamic_context_parallel/benchmark_dcp.sh
```

For stable numbers, keep the same GPU allocation, run more iterations, and
avoid checkpointing or evaluation during the measured window.
