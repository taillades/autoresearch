# autoresearch

This is an experiment to have the LLM do its own research.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar5`). The branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current master.
3. **Read the in-scope files**: The repo is small. Read these files for full context:
   - `README.md` — repository context.
   - `prepare.py` — fixed constants, data prep, tokenizer, dataloader, evaluation. Do not modify.
   - `train.py` — the file you modify. Model architecture, optimizer, training loop.
4. **Verify data exists**: Check that `~/.cache/autoresearch/` contains data shards and a tokenizer. If not, tell the human to run `uv run prepare.py`.
5. **Initialize results.tsv**: Create `results.tsv` with just the header row. The baseline will be recorded after the first run.
6. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment runs **data-parallel on 2 GPUs** (torchrun, 2 ranks). The training script runs for a **fixed time budget of 5 minutes** (wall clock training time, excluding startup/compilation). `train.py` shards the stream so each rank trains on disjoint data, averages gradients across ranks, and runs the fixed `evaluate_bpb` on rank 0.

### Environment (this machine — `lambda-2xh100`)

These are hard operational constraints for this box. Get them wrong and you waste runs.

- **`uv` lives in `~/.local/bin`.** Prefix commands with `export PATH="$HOME/.local/bin:$PATH"` (or use the absolute path) so `uv` resolves.
- **Use both GPUs (0 and 1) via torchrun.** Both H100s are free. Launch with `CUDA_VISIBLE_DEVICES=0,1 uv run torchrun --standalone --nproc_per_node=2 train.py`. (If the human says a GPU is taken, drop to `--nproc_per_node=1` and pin the free one.)
- **2-GPU runs are only comparable to each other.** Disjoint striding roughly doubles tokens-seen in the fixed budget, so `val_bpb` is *not* comparable to single-GPU history or other people's runs. Always compare against the 2-GPU baseline (the first run on this branch), not the old single-GPU 0.9952.
- **Need ~24 train shards.** Disjoint 2-rank striding consumes ~2× tokens; with too few shards the streams wrap and repeat data. If `~/.cache/autoresearch/data` has fewer than ~24 shards, run `uv run prepare.py --num-shards 24` first.
- **Launch detached and poll the log — never stream it.** A foreground run that returns early kills the process group mid-training (observed: a run died at step ~187 with no traceback because of this). Launch with:

  ```bash
  export PATH="$HOME/.local/bin:$PATH"
  cd ~/autoresearch
  nohup env CUDA_VISIBLE_DEVICES=0,1 uv run torchrun --standalone --nproc_per_node=2 train.py > run.log 2>&1 &
  ```

  Then wait ~5.5 min (300s budget + ~30s startup/compile + eval) and read the result with `grep`. Do not `tee`, do not block on a foreground call for the full 5 min, and do not dump the per-step log into context (it's thousands of `\r`-joined lines — use `grep "^val_bpb:\|^peak_vram_mb:" run.log`).
- The summary reports `num_gpus`, and `mfu_percent` / `total_tokens_M` are aggregated across both ranks. Watch `peak_vram_mb` (per-GPU) as you scale — the H100 has 80 GB but stay well under it.

**What you CAN do:**
- Modify `train.py` — this is the only file you edit. Everything is fair game: model architecture, optimizer, hyperparameters, training loop, batch size, model size, etc.

**What you CANNOT do:**
- Modify `prepare.py`. It is read-only. It contains the fixed evaluation, data loading, tokenizer, and training constants (time budget, sequence length, etc).
- Install new packages or add dependencies. You can only use what's already in `pyproject.toml`.
- Modify the evaluation harness. The `evaluate_bpb` function in `prepare.py` is the ground truth metric.

**The goal is simple: get the lowest val_bpb.** Since the time budget is fixed, you don't need to worry about training time — it's always 5 minutes. Everything is fair game: change the architecture, the optimizer, the hyperparameters, the batch size, the model size. The only constraint is that the code runs without crashing and finishes within the time budget.

**VRAM** is a soft constraint. Some increase is acceptable for meaningful val_bpb gains, but it should not blow up dramatically.

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds ugly complexity is not worth it. Conversely, removing something and getting equal or better results is a great outcome — that's a simplification win. When evaluating whether to keep a change, weigh the complexity cost against the improvement magnitude. A 0.001 val_bpb improvement that adds 20 lines of hacky code? Probably not worth it. A 0.001 val_bpb improvement from deleting code? Definitely keep. An improvement of ~0 but much simpler code? Keep.

**The first run**: Your very first run should always be to establish the baseline, so you will run the training script as is.

## Research direction

The model in `train.py` is a tuned nanochat-style GPT (Muon+AdamW, value embeddings, sliding-window FA3 attention, logit softcap). All tunable knobs are the UPPERCASE constants at the top of the hyperparameter section (~lines 432–451): `DEPTH`, `ASPECT_RATIO`, `HEAD_DIM`, `WINDOW_PATTERN`, `TOTAL_BATCH_SIZE`, `DEVICE_BATCH_SIZE`, the per-group LRs, `WEIGHT_DECAY`, `ADAM_BETAS`, and the warmup/warmdown schedule.

**Harness prerequisite — 2-GPU DDP.** This box has 2 free H100s. Before tuning, `train.py` is adapted to run data-parallel across both GPUs (torchrun, 2 ranks), and a fresh 2-GPU baseline is recorded. All tuning below happens on that 2-GPU harness so deltas reflect the real setup. (The fixed `val_bpb` eval in `prepare.py` is unchanged and run on rank 0.)

Tune in two explicit phases — finish Phase 1 before moving to Phase 2. Within each phase, change **one knob at a time** so every `val_bpb` delta is attributable, and always compare against the current branch-best (not just the baseline).

**Phase 1 — Hyperparameters (do these first):**
1. **Learning rates**: sweep `MATRIX_LR` (Muon) and `EMBEDDING_LR` / `UNEMBEDDING_LR` / `SCALAR_LR`. Usually the single biggest, zero-complexity movers.
2. **LR schedule**: `WARMUP_RATIO`, `WARMDOWN_RATIO`, `FINAL_LR_FRAC`.
3. **Compute-optimal model size**: under the fixed 5-min budget, smaller models take more steps/tokens. Trade `DEPTH` (and `ASPECT_RATIO` / `HEAD_DIM` that set width) to find the sweet spot; watch `num_steps` / `total_tokens_M` vs `val_bpb`.
4. **Batch size**: `TOTAL_BATCH_SIZE` (tokens/step) and `DEVICE_BATCH_SIZE` (per-GPU memory/throughput). Larger micro-batches can raise MFU; balance against fewer steps. Note the effective global batch is now `2 * TOTAL_BATCH_SIZE` across ranks.

**Phase 2 — Training settings / optimizer (after Phase 1 has converged):**
5. **Regularization**: `WEIGHT_DECAY` and its decay schedule, `ADAM_BETAS`.
6. **Muon internals**: momentum schedule (`get_muon_momentum`), `ns_steps`, `beta2`.
7. **Optimizer structure**: per-group LR ratios, optimizer variants, anything in `setup_optimizer` / `MuonAdamW`.

**Phase 3 — Architecture (last, only if Phases 1–2 are exhausted):** `WINDOW_PATTERN`, `HEAD_DIM`, MLP ratio, value-embedding placement. Higher risk and complexity — weigh hard against the simplicity criterion above.

## Output format

Once the script finishes it prints a summary like this:

```
---
val_bpb:          0.997900
training_seconds: 300.1
total_seconds:    325.9
peak_vram_mb:     45060.2
mfu_percent:      39.80
total_tokens_M:   499.6
num_steps:        953
num_params_M:     50.3
depth:            8
```

Note that the script is configured to always stop after 5 minutes, so depending on the computing platform of this computer the numbers might look different. You can extract the key metric from the log file:

```
grep "^val_bpb:" run.log
```

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated, NOT comma-separated — commas break in descriptions).

The TSV has a header row and 5 columns:

```
commit	val_bpb	memory_gb	status	description
```

1. git commit hash (short, 7 chars)
2. val_bpb achieved (e.g. 1.234567) — use 0.000000 for crashes
3. peak memory in GB, round to .1f (e.g. 12.3 — divide peak_vram_mb by 1024) — use 0.0 for crashes
4. status: `keep`, `discard`, or `crash`
5. short text description of what this experiment tried

Example:

```
commit	val_bpb	memory_gb	status	description
a1b2c3d	0.997900	44.0	keep	baseline
b2c3d4e	0.993200	44.2	keep	increase LR to 0.04
c3d4e5f	1.005000	44.0	discard	switch to GeLU activation
d4e5f6g	0.000000	0.0	crash	double model width (OOM)
```

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch/mar5` or `autoresearch/mar5-gpu0`).

LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on
2. Tune `train.py` with an experimental idea by directly hacking the code.
3. git commit
4. Run the experiment **detached** (see Environment section): `nohup env CUDA_VISIBLE_DEVICES=1 uv run train.py > run.log 2>&1 &`, then sleep ~5.5 min before reading. Redirect everything — do NOT use tee or let output flood your context.
5. Read out the results: `grep "^val_bpb:\|^peak_vram_mb:" run.log`
6. If the grep output is empty, the run crashed. Run `tail -n 50 run.log` to read the Python stack trace and attempt a fix. If you can't get things to work after more than a few attempts, give up.
7. Record the results in the tsv (NOTE: do not commit the results.tsv file, leave it untracked by git)
8. If val_bpb improved (lower), you "advance" the branch, keeping the git commit
9. If val_bpb is equal or worse, you git reset back to where you started

The idea is that you are a completely autonomous researcher trying things out. If they work, keep. If they don't, discard. And you're advancing the branch so that you can iterate. If you feel like you're getting stuck in some way, you can rewind but you should probably do this very very sparingly (if ever).

**Timeout**: Each experiment should take ~5 minutes total (+ a few seconds for startup and eval overhead). If a run exceeds 10 minutes, kill it and treat it as a failure (discard and revert).

**Crashes**: If a run crashes (OOM, or a bug, or etc.), use your judgment: If it's something dumb and easy to fix (e.g. a typo, a missing import), fix it and re-run. If the idea itself is fundamentally broken, just skip it, log "crash" as the status in the tsv, and move on.

**NEVER STOP**: Once the experiment loop has begun (after the initial setup), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and expects you to continue working *indefinitely* until you are manually stopped. You are autonomous. If you run out of ideas, think harder — read papers referenced in the code, re-read the in-scope files for new angles, try combining previous near-misses, try more radical architectural changes. The loop runs until the human interrupts you, period.

As an example use case, a user might leave you running while they sleep. If each experiment takes you ~5 minutes then you can run approx 12/hour, for a total of about 100 over the duration of the average human sleep. The user then wakes up to experimental results, all completed by you while they slept!
