# 2-GPU autoresearch — portable runbook

Reproduce the 2-GPU data-parallel training harness (branch `autoresearch/jun5`) on another machine.

## What's on the branch

Two commits on top of upstream `master`:

- `b80197a` — 2-GPU DDP harness in `train.py`: torchrun init, per-rank device, rank-0-only logging, `stride_loader` (each rank trains on a disjoint strided slice of the stream), gradient `all_reduce(AVG)` before the optimizer step, collective stop (ranks exit lockstep), rank-0-only eval/summary with global-token + `num_gpus` reporting.
- `b5f2fd3` — `MATRIX_LR 0.04 -> 0.06` (current branch-best).

`prepare.py` is unchanged (read-only, per project rules). `results.tsv` is gitignored, so the current results are reproduced in the table at the bottom for reference.

## Hardware / software prereqs

- 2× NVIDIA GPU, ≥ ~48 GB each (baseline config peaks ~44 GB/GPU). Fewer/more GPUs: see "Different GPU count".
- NVIDIA driver supporting CUDA 12.8 (deps pull the `cu128` torch wheels).
- `git`, and `uv` (the only Python tooling needed; it manages Python 3.10+ and all deps).

Install `uv` if missing:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"   # uv installs here
```

## 1. Get the code

The branch is local-only right now. Pick one transfer method.

**Option A — push to your fork (recommended).** On *this* machine:

```bash
cd ~/autoresearch
git push taillades autoresearch/jun5
```

Then on the *other* machine:

```bash
git clone git@github.com:taillades/autoresearch.git
cd autoresearch
git checkout autoresearch/jun5
```

**Option B — git bundle over scp (no GitHub).** On this machine:

```bash
cd ~/autoresearch
git bundle create /tmp/autoresearch-jun5.bundle origin/master..autoresearch/jun5 --branches=autoresearch/jun5
# actually bundle the full branch so it stands alone:
git bundle create /tmp/autoresearch-jun5.bundle autoresearch/jun5
scp /tmp/autoresearch-jun5.bundle other-machine:/tmp/
```

On the other machine:

```bash
git clone /tmp/autoresearch-jun5.bundle autoresearch
cd autoresearch
git checkout autoresearch/jun5
```

## 2. Install dependencies

```bash
cd autoresearch
uv sync          # creates .venv with torch 2.9.1 (cu128) and everything else
```

## 3. Prepare data

Disjoint 2-rank striding consumes ~2× tokens in the fixed 5-min budget, so download enough shards that the streams don't wrap/repeat:

```bash
export PATH="$HOME/.local/bin:$PATH"
uv run prepare.py --num-shards 24
```

Data + tokenizer land in `~/.cache/autoresearch/`. (Default is 10 shards — too few for 2 GPUs.)

## 4. Run training (2 GPUs)

Launch **detached** and poll the log — a foreground call that returns early can kill the process group mid-run.

```bash
export PATH="$HOME/.local/bin:$PATH"
cd autoresearch
nohup env CUDA_VISIBLE_DEVICES=0,1 uv run torchrun --standalone --nproc_per_node=2 train.py > run.log 2>&1 &
```

Wait ~5.5 min (300s train budget + startup/compile + eval), then read the result:

```bash
grep "^val_bpb:\|^peak_vram_mb:\|^num_steps:\|^num_gpus:" run.log
```

Do **not** `tee` or dump the per-step log into a terminal — it's thousands of `\r`-joined lines. A healthy run reports `num_gpus: 2`, `mfu_percent` ~60 (aggregate), `peak_vram_mb` ~45000 per GPU.

If `grep` is empty the run crashed — inspect with:

```bash
tail -n 50 run.log
tr '\r' '\n' < run.log | grep -E "OutOfMemory|Error|Traceback" | tail
```

## Different GPU count

`train.py` keys off torchrun env vars, so the only change is `--nproc_per_node`:

- **1 GPU:** `CUDA_VISIBLE_DEVICES=0 uv run torchrun --standalone --nproc_per_node=1 train.py` (or just `uv run train.py`). `WORLD_SIZE=1` disables the DDP/stride path. Note: single-GPU `val_bpb` is NOT comparable to 2-GPU numbers (sees ~half the tokens).
- **4 GPUs:** `CUDA_VISIBLE_DEVICES=0,1,2,3 ... --nproc_per_node=4`. Effective global batch = `N * TOTAL_BATCH_SIZE`. Bump `--num-shards` to ~`12 * N` so the disjoint streams don't wrap, and re-establish a baseline at that GPU count (token budget changes ⇒ not comparable across N).

## Comparability caveat

Going to N GPUs scales tokens-seen in the fixed 5-min budget, so `val_bpb` is only comparable **among runs at the same GPU count**. Always compare against the baseline established at your N, not the single-GPU upstream 0.9952.

## Experiment loop (how tuning proceeds)

See `program.md` for the full spec. In short, on the branch: edit `train.py` (one knob) → `git commit` → launch detached → wait → `grep val_bpb` → append a row to `results.tsv` (tab-separated, gitignored) → if `val_bpb` improved keep the commit, else `git reset --hard <prev>`. Tuning order: Phase 1 hyperparameters (LRs → schedule → model size → batch size), Phase 2 optimizer/training settings, Phase 3 architecture last.

## Current results (this branch, 2× H100)

```
commit   val_bpb    memory_gb  status   description
b80197a  0.984485   44.0       keep     2-GPU DDP baseline (stride loader, grad all-reduce)
b5f2fd3  0.984188   44.0       keep     MATRIX_LR 0.04 -> 0.06   <-- branch-best
90449a7  0.986954   44.0       discard  MATRIX_LR 0.06 -> 0.10 (too high)
3b9ddc9  0.985156   44.0       discard  MATRIX_LR 0.06 -> 0.08 (slightly worse)
```

Branch-best so far: **`val_bpb` 0.984188** at `MATRIX_LR = 0.06`. The Muon matrix LR is near-flat/already well-tuned (only ~0.03% gain), degrading above 0.08.
