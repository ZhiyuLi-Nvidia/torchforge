# TorchForge vs NeMo-RL: Architecture Comparison

A detailed comparison of two distributed RL post-training frameworks:
- **TorchForge** — Monarch-based, PyTorch-native actor framework
- **NeMo-RL** — Ray-based distributed training framework

---

## Table of Contents

1. [Design Philosophy](#1-design-philosophy)
1.5. [Performance Benchmark: Qwen3-32B GRPO](#performance-benchmark-qwen3-32b-grpo-4-nodes--32-gpus)
2. [Coordinator & Orchestration](#2-coordinator--orchestration)
3. [Colocated vs Non-Colocated Design](#3-colocated-vs-non-colocated-design)
4. [Weight Transfer & Sync](#4-weight-transfer--sync)
5. [Data Flow (Tensors, Logprobs, Generation Data)](#5-data-flow-tensors-logprobs-generation-data)
6. [Replay Buffer & Training Stages](#6-replay-buffer--training-stages)
7. [Dynamic Sampling & DAPO](#7-dynamic-sampling--dapo)
8. [Dynamic Batching (Training/Reward)](#8-dynamic-batching-trainingreward)
9. [Features Matrix](#9-features-matrix)
10. [Summary](#10-summary)

---

## 1. Design Philosophy

### TorchForge: "Algorithms, not infrastructure"

Core principles (from docs):
1. Write RL logic without distributed systems code
2. Support **any degree of asynchrony** — from synchronous PPO to fully async off-policy
3. Composable components via the actor model
4. Built on Monarch's single-controller model

Architecture layers:
```
Your RL Code
    ↓
TorchForge Service Layer (routing, load balancing, health checks)
    ↓
Monarch Actor Layer (ActorMesh, ProcMesh, message passing)
    ↓
Physical Hardware (GPUs, processes)
```

The continuous-rollout + replay-buffer architecture is a first-class design choice
that naturally enables DAPO-style dynamic sampling without explicit flags.

**Important caveat: TorchForge is async by nature.** Rollout and training run
as independent `asyncio.Task`s — there is no true synchronous mode. Even with
`off_by_n: 0`, the generator keeps producing episodes during the ~120s weight
transfer window; those stale episodes are evicted by the replay buffer before
sampling, guaranteeing on-policy correctness but wasting generation compute
(~1300 episodes discarded per step in a Qwen3-32B benchmark). Increasing
`off_by_n` trades data freshness for throughput by allowing mildly off-policy
episodes to be reused instead of discarded. See
[Section 7](#7-async-by-nature-mimicking-sync-in-torchforge) for a detailed
breakdown with log evidence.

### NeMo-RL: "Hackable, scalable, performant"

Core principles:
1. **Modular** — separate backends (DTensor vs Megatron, vLLM vs SGLang vs Megatron inference)
2. **Interface-based** — `GenerationInterface`, `EnvironmentInterface`, `ColocatablePolicyInterface`
3. **Performance-first** — FP8 end-to-end, sequence packing, CUDA IPC, NCCL, dynamic batching
4. **Production-ready** — multiple algorithms (GRPO, DPO, SFT, RM, distillation)

Both synchronous and asynchronous training modes are supported, with the
synchronous path being the more mature default.

---

## Performance Benchmark: Qwen3-32B GRPO (4 nodes / 32 GPUs)

**Setup:** Qwen3-32B, 4×8 H100 GPUs (Generator 16 GPUs TP=4, Trainer 8 GPUs FSDP=4×TP=2, Ref Model 8 GPUs FSDP=4×TP=2), global_batch_size=1024, group_size=32, max_tokens=2048. Averaged over 7 steady-state steps (step 1 warmup excluded).

exp run: https://wandb.ai/nvidia/torchforge-dev-zhiyul/runs/pki1rfv1?nw=nwuserzhiyul

### Step Time Breakdown

```
Training Step = wait_for_buffer + train + weight_sync
  440.0s      =    162.9s       + 151.9s +  125.3s
```

| Phase                  | Avg (s) | % of Step | Detail |
|------------------------|---------|-----------|--------|
| Waiting for Buffer     |  162.9  |   37.0%   | Trainer idle, waiting for rollouts to fill replay buffer |
| Training (fwd+bwd+opt) |  151.9  |   34.5%   | 256 grad-accum micro-batches (GBS 1024 / LBS 1 / DP 4) |
| Weight Sync            |  125.3  |   28.5%   | push (13.5s) + generator load (106.6s) + drop (5.2s) |
| **Total**              | **440.0** | **100%** | |

**Weight Sync breakdown** — all three stages run sequentially after training
(see `apps/grpo/main.py` lines 363–371):

1. **push_weights** (13.5s) — Trainer gathers the FSDP-sharded state dict,
   converts to HF format, and writes each parameter to **torchstore** (`ts.put()`).
2. **update_weights** (106.6s) — Coordinator calls `generator.update_weights.fanout()`
   across all 4 vLLM replicas. Each replica pauses generation, fetches the new
   weights from torchstore into vLLM workers, then resumes generation. The call
   blocks until every replica finishes loading (~89s generator-side load time +
   overhead).
3. **drop_weights** (5.2s) — Deletes the previous version's keys from torchstore
   (`ts.delete()`) to free memory.

Rollout per-iteration (8 threads in parallel, feeds the buffer):

| Rollout Phase        | Avg (s) | Max (s) |
|----------------------|---------|---------|
| Generation (vLLM)    |  35.5   | ~125    |
| Ref Logprob Calc     |  50.3   |  ~65    |
| Reward Eval          |   0.04  |   —     |
| **Rollout Total**    | **85.9**| **~172**|

> **Why is the generation max (~125s) so much higher than avg (~35.5s)?**
> The 8 rollout threads run continuously, but during `update_weights` (106.6s)
### Tokens / sec / GPU

```
Sequences per step   = 1,312
Avg prompt tokens    = 94.8
Avg response tokens  = 1,232.6
Total tokens / step  = 1,312 × (94.8 + 1,232.6) = 1,741,575

Step time            = 440.0s
Total GPUs           = 32

Tokens/sec/GPU       = 1,741,575 / 440.0 / 32 = 123.7 tokens/sec/GPU
```

For reference, NeMo-RL reports **571 tokens/sec/GPU** for Qwen3-32B
([performance summary](https://docs.nvidia.com/nemo/rl/latest/about/performance-summary.html)) —
roughly **4.6× higher** throughput.

Key factors behind the gap:

* **Weight sync overhead (28.5% of step time):** TorchForge's push-to-torchstore →
  generator-load → drop cycle costs 125.3s per step. NeMo-RL uses CUDA IPC /
  NCCL for in-place weight updates, making this nearly negligible.
* **No Megatron-Core backend:** TorchForge relies on torchtitan (FSDP + TP) which
  lacks Megatron-Core optimizations, limiting training speed and memory efficiency.
* **No sequence packing:** Each micro-batch trains on a single padded sequence
  (local_batch_size=1), wasting compute on padding tokens. NeMo-RL packs
  variable-length sequences to maximize GPU utilization.
* **Non-colocated architecture:** TorchForge's actor model places each role on
  a separate mesh, requiring a dedicated node (8 GPUs) just for the reference
  model — those GPUs sit idle outside of logprob computation. NeMo-RL colocates
  the ref model with the trainer via parameter time-sharing on the same GPUs,
  eliminating the extra node entirely.

---

## 2. Coordinator & Orchestration

### TorchForge: Monarch

Monarch is a PyTorch-native distributed actor framework. The coordinator is the
Python `asyncio` event loop in `apps/grpo/main.py` driving two concurrent
coroutines:

```python
rollout_tasks = [asyncio.create_task(continuous_rollouts(thread_id=i))
                 for i in range(num_rollout_threads)]
training_task = asyncio.create_task(continuous_training())
```

Key abstractions:
- **`ForgeActor`** with `@endpoint` decorated methods for RPC
- **`Service`** for replicated actors with load balancing and fault tolerance
- **`ProcMesh` / `HostMesh`** for mapping actors to physical resources
- Communication via `.call()`, `.call_one()`, `.fanout()`, `.route()`

The coordinator runs on a **login node** and submits separate Slurm jobs for
policy and rollout workers via `SlurmLauncher`.

### NeMo-RL: Ray

The coordinator is the **driver process** (main Python script):

- **`RayVirtualCluster`** — manages GPU placement groups (SPREAD/PACK/STRICT_PACK)
- **`RayWorkerGroup`** — manages collections of `@ray.remote` actors
- **`RayWorkerBuilder`** — creates isolated Ray actors with separate `runtime_env`

| Aspect | TorchForge (Monarch) | NeMo-RL (Ray) |
|--------|---------------------|---------------|
| Actor model | PyTorch-native, `@endpoint` RPC | `@ray.remote` actors |
| Resource mgmt | Slurm jobs via `sbatch` | Ray placement groups |
| Isolation | Slurm job boundaries + containers | `runtime_env` with separate Python venvs |
| Serialization | cloudpickle over TCP / Unix sockets | Ray serialization (Arrow-based + pickle fallback) |
| Fault tolerance | Monarch retry + Service replicas | Ray actor restart policies |
| Coordinator location | Compute node (Slurm allocation) | Anywhere Ray head is accessible |

Note: Ray serialization is sequential when broadcasting to workers, introducing a bottleneck at scale. Monarch's custom message-passing layer over sockets might be a better solution.

---

## 3. Colocated vs Non-Colocated Design

### TorchForge: No colocation — strictly disjoint GPU ownership

TorchForge does **not** support GPU colocation in the NeMo-RL sense (no
time-multiplexing, no memory swapping). Every actor gets an **exclusive,
statically-partitioned GPU allocation** via `GpuManager`, which permanently
removes assigned GPUs from the available pool. No two actors ever share the
same GPU.

Multiple actors **can share the coordinator (driver) node** when they omit the
`hosts` field — `GpuManager` partitions the coordinator's GPUs into disjoint
slices. However, this is limited to **single-node actors** since the fallback
is `this_host()` (one node). An actor that needs multi-node parallelism (e.g.,
a trainer with TP across multiple nodes) must set `hosts: N` and gets its own
remote Slurm allocation — it cannot share a node with other actors.

```yaml
# Typical layout: each actor on separate Slurm allocations
generator: { hosts: 1, num_replicas: 2 }   # 2 separate nodes
ref_model: { hosts: 1 }                     # 1 separate node
trainer:   { hosts: 2 }                     # 2 separate nodes
```

**`replicas_per_host`** (local extension, not in upstream `main`): packs
multiple replicas of the **same rollout service** onto one node — e.g.,
`replicas_per_host: 2` on a generator with `num_replicas: 2` puts both
replicas on one node, each getting half the GPUs. Both replicas serve the
same rollout engine (not different actor types).

**Implication**: GPU allocations are always static and exclusive for the
lifetime of the job. There is no GPU memory swapping or time-multiplexing.
The node-sharing pattern (coordinator-local) only works for small actors
that fit on a single node and is not practical for multi-node training runs.

Weight sync in both modes uses **TorchStore** (same mechanism regardless of
whether actors are on the same node or different nodes).

### NeMo-RL: Colocated = same GPUs, time-multiplexed

NeMo-RL's colocated mode is fundamentally different — training and inference
run on the **exact same GPUs** and take turns via explicit memory management.
Isolation is provided by **Ray actors** (separate processes, `runtime_env`),
not Slurm.

- **Colocated** (`colocated.enabled: true`): training and inference **share all
  GPUs** on each node. The framework time-multiplexes by swapping GPU memory:
  1. `offload_before_refit()` — offloads optimizer states to CPU, freeing GPU memory
  2. `prepare_for_generation(tags=["weights"])` — loads vLLM model into freed GPU memory
  3. Weight sync via **ZMQ + CUDA IPC** (zero-copy GPU-to-GPU)
  4. Generation runs using all GPUs
  5. `offload_after_refit()` — restores optimizer states back to GPU
  6. `prepare_for_generation(tags=["kv_cache"])` — allocates KV cache
  7. Training runs using all GPUs

  This means a node with 8 GPUs can use **all 8 for training AND all 8 for
  inference** — just not simultaneously.

- **Non-colocated** (`colocated.enabled: false`): training and inference on
  **separate GPU pools** (separate Ray placement groups on different nodes):
  - No memory swapping needed
  - Weight sync via **NCCL broadcast** across nodes
  - Supports parallel initialization of vLLM and policy

```python
# refit_policy_generation() in grpo.py
if colocated_inference:
    policy.offload_before_refit()
    policy_generation.prepare_for_generation(tags=["weights"])
    futures_train = policy.stream_weights_via_ipc_zmq(buffer_size_bytes=...)
    futures_inference = policy_generation.update_weights_via_ipc_zmq()
    ray.get(futures_train); ray.get(futures_inference)
    policy.offload_after_refit()
    policy_generation.prepare_for_generation(tags=["kv_cache"])
else:
    futures_train = policy.broadcast_weights_for_collective(kv_scales=...)
    futures_inference = policy_generation.update_weights_from_collective()
    ray.get(futures_train); ray.get(futures_inference)
```

| Aspect | TorchForge | NeMo-RL |
|--------|-----------|---------|
| Colocation | **Not supported** — GPUs are statically partitioned | Yes — same GPUs, time-multiplexed |
| Isolation mechanism | Slurm jobs + containers | Ray actors + `runtime_env` |
| GPU sharing | No — exclusive ownership per actor | Yes — offload/reload cycle |
| All-GPU training + inference | Not possible on same node | Yes (time-multiplexed) |
| Weight sync | TorchStore (same mechanism always) | Colocated: ZMQ + CUDA IPC; Non-colocated: NCCL |
| Async GRPO | Yes (GPUs always available per actor) | Colocated: not supported; Non-colocated: supported |

---

## 4. Weight Transfer & Sync

### TorchForge: TorchStore + Shared Memory Prefetch

**Push** (trainer → TorchStore) — **sequential**:
1. Trainer gathers full unsharded state dict via `get_model_state_dict()`
2. Converts TorchTitan keys to HuggingFace format
3. Stores each parameter **one at a time** in a sequential `for` loop:
   ```python
   for name, param in hf_state_dict.items():
       key = get_param_key(policy_version, name)
       await ts.put(key, param)   # sequential await per parameter
   ```
   This is a potential bottleneck — no `asyncio.gather()` or batch put is used.

**Pull** (TorchStore → generator) — **parallel**:
- **Prefetch path** (default): 8 parallel fetcher processes (`_WeightFetcher`
  actors) are spawned. Parameters are distributed **round-robin** across
  fetchers, and all fetchers run concurrently via `asyncio` futures:
  ```python
  futures = []
  for i, names in enumerate(split_keys(hf_param_names)):
      fut = self.weight_fetchers.slice(procs=i).fetch.call_one(version=version, param_names=names)
      futures.append(fut)
  sub_state_dicts = [await fut for fut in futures]   # all 8 fetchers run in parallel
  ```
  Each fetcher writes to POSIX shared memory (`SharedTensor`). The entire
  prefetch **overlaps with vLLM's `pause_generation(wait_for_inflight_requests=True)`**,
  so I/O happens while the engine drains in-flight requests. vLLM workers then
  read from shared memory (zero-copy attach).
- **Direct path** (fallback): each vLLM worker fetches independently from TorchStore.

**Net effect**: push is sequential (one `ts.put` at a time), but pull is
parallel (8 fetcher processes) and overlapped with the generation pause.

### NeMo-RL: ZMQ IPC or NCCL

**Colocated (ZMQ + CUDA IPC)**:
1. Training worker packs weights into a **ping-pong double buffer** on GPU
2. Sends CUDA IPC handles via ZMQ sockets (addressed by device UUID)
3. Inference worker rebuilds CUDA tensors from IPC handles — **zero-copy GPU-to-GPU**
4. ACK-based flow control; ping-pong overlap hides latency
5. Streaming with batched packing (512-byte aligned)

**Non-colocated (NCCL)**:
1. Training rank 0 broadcasts to all inference workers via `PyNcclCommunicator`
2. `packed_broadcast_consumer()` for efficient tensor packing
3. Works across nodes

**FP8 handling**: Both ZMQ and NCCL paths call `_maybe_process_fp8_kv_cache()`
after weight loading for static FP8 quantization scales.

| Aspect | TorchForge | NeMo-RL |
|--------|-----------|---------|
| Colocated mechanism | TorchStore → shared memory | CUDA IPC via ZMQ (GPU-to-GPU zero-copy) |
| Cross-node mechanism | TorchStore (KV store) | NCCL broadcast |
| Push parallelism | **Sequential** (one `ts.put` per param) | Batched packing (fewer large transfers) |
| Pull parallelism | **Parallel** (8 fetcher processes) | Parallel (NCCL collective / ZMQ streaming) |
| Overlap strategy | Prefetch during vLLM pause/drain | Ping-pong double buffering |
| FP8 weight sync | Not supported | Full FP8 + KV cache scale sync |
| Versioning | Explicit version prefix in KV keys | Weight version tracked externally |

---

## 5. Data Flow (Tensors, Logprobs, Generation Data)

### TorchForge

Data flows as **`Episode` dataclass objects** through Monarch RPC:

```
Generator.generate → Completion (token_ids, logprobs, text)
    ↓
Episode constructed (generator_logprobs, loss_mask, request/response tensors)
    ↓
RewardActor.evaluate_response → reward (float)
    ↓
RefModel.forward → ref_logprobs (tensor) [optional]
    ↓
ComputeAdvantages.compute → advantage (float, group-normalized)
    ↓
ReplayBuffer.add(episode)
    ↓
ReplayBuffer.sample → list[Episode]
    ↓
collate() → TrainBatch(model_inputs, loss_inputs)
    ↓
Trainer.train_step(TrainBatch)
```

- **Logprobs computed at generation time** by vLLM and carried through the pipeline
- **Ref logprobs** computed by a dedicated ref model actor
- `TrainBatch` cleanly separates `model_inputs` (tokens) from `loss_inputs`
  (logprobs, mask, advantages, ref_logprobs)

### NeMo-RL

Data flows as **`BatchedDataDict`** — a generic dictionary container:

```
DataLoader → BatchedDataDict[DatumSpec] (message_log, token_ids)
    ↓
repeat_interleave(num_generations_per_prompt)
    ↓
run_multi_turn_rollout → updated BatchedDataDict (output_ids, logprobs, generation_lengths)
    ↓
Environment → total_reward added to batch
    ↓
calculate_baseline_and_std_per_prompt → advantages
    ↓
BatchedDataDict[ClippedPGLossDataDict] (input_ids, advantages, generation_logprobs, token_mask)
    ↓
policy.get_logprobs(train_data) → prev_logprobs (re-computed forward pass)
policy.get_reference_policy_logprobs(train_data) → reference_logprobs
    ↓
policy.train(train_data, loss_fn)
```

Key difference: **NeMo-RL re-computes current logprobs and ref logprobs at
training time** (forward pass before backward). This is essential for
importance-sampling correction with off-policy data.

`BatchedDataDict` supports: `shard_by_batch_size()`, `all_gather()`, sequence
packing integration, dynamic batching preprocessing, variable-length sequences.

| Aspect | TorchForge | NeMo-RL |
|--------|-----------|---------|
| Data container | `Episode` dataclass + `TrainBatch` | `BatchedDataDict` (generic dict) |
| Logprob computation | At generation time (vLLM) | Re-computed at training time (forward pass) |
| Ref logprobs | Separate ref model actor | Integrated into policy (ref weights stored) |
| Variable-length | Fixed-length padded | Variable-length with packing/dynamic batching |
| Serialization | Monarch cloudpickle (rich objects) | Ray serialization + CPU tensors |

---

## 6. Replay Buffer & Training Stages

### TorchForge

A Monarch actor with an in-memory `deque`. Individual episodes are stored and
sampled, mixing prompts across groups.

```python
@dataclass
class BufferEntry:
    data: Episode
    sample_count: int = 0   # tracks resampling
```

**Eviction** (two combined policies):
- **Age-based**: `policy_version - entry.policy_version > max_policy_age`
- **Resample-count**: `sample_count >= max_resample_count`

**Sampling**: Random from valid entries; episodes can be **resampled** (used
multiple times). Reshapes to `(dp_size, batch_size, ...)` for data-parallel
training.

**Training stages** (continuous, concurrent):
1. `continuous_rollouts()` — generates episodes, computes rewards + advantages, adds to buffer
2. `continuous_training()` — samples from buffer, trains, pushes weights, updates generator

### NeMo-RL

**Synchronous mode** (`grpo_train`): No replay buffer. Direct pipeline per step:
generate → reward → advantages → logprobs → train → weight sync → repeat.

**Async mode** (`async_grpo_train`): Ray remote actor buffer with per-prompt
trajectory groups.

```python
@ray.remote
class ReplayBuffer:
    trajectories = []
    trajectory_versions = []       # weight version used for generation
    target_weight_versions = []    # intended training step
```

Each trajectory is **pre-assigned a target training step**. Sampling only
returns trajectories where `target_weight_version == current_weight_version`.
Consumed trajectories are **removed** (no resampling).

An `AsyncTrajectoryCollector` Ray actor manages background generation with:
- Semaphore-limited in-flight generation requests
- In-flight weight update support (AREAL/Magistral style)
- Pause/resume for refit coordination

| Aspect | TorchForge | NeMo-RL |
|--------|-----------|---------|
| Async by default | Yes (always continuous) | No (sync default, async optional) |
| Buffer granularity | Individual episodes | Per-prompt groups |
| Resampling | Yes (configurable) | No (consume-once) |
| Eviction strategy | Age + resample count (soft) | Target-weight matching (hard) |
| Trajectory assignment | Random sampling from pool | Pre-assigned to specific training step |
| Sync mode | Not applicable (always async) | Direct pipeline, no buffer |

### On-Policy vs Off-Policy: The `off_by_n` Knob

TorchForge is **async by design** — rollout and training run as concurrent
`asyncio` tasks that never stop. During weight transfer (push → pause
generator → fetch → load → resume), rollout threads continue generating
episodes with the **old weights**, producing stale data that enters the buffer.

The `off_by_n` config (maps to `replay_buffer.max_policy_age`) controls how
this staleness is handled:

- **`off_by_n: 0`** — strict on-policy. Only episodes from the current weight
  version survive eviction. All stale episodes are discarded before sampling.
  This is equivalent to synchronous training in terms of data freshness, but
  **wastes generation compute** — episodes generated during the weight transfer
  window are thrown away.

- **`off_by_n: 1`** — mild off-policy. Episodes from the previous version are
  also accepted. Reduces waste and improves throughput; the PPO/GRPO clip
  objective partially corrects for staleness.

- **`off_by_n: N`** — fully off-policy. Maximizes GPU utilization by reusing
  generation work, at the cost of stale training data.

Typical timeline of one training cycle with `off_by_n: 0`:

```
Training step N completes
  → push_weights: generator still producing stale episodes
  → update_weights: generator pauses, fetches new weights, resumes
  → training loop evicts ALL stale episodes, waits for fresh ones
  → rollout threads generate new-version episodes
Training step N+1 begins
```

**Comparison with NeMo-RL sync mode**: NeMo-RL's synchronous `grpo_train` is a
lockstep pipeline — generation only happens after weight sync, so no stale data
is ever produced. No replay buffer is needed. The tradeoff is that GPUs are
idle during non-active phases (training GPUs idle during generation, and vice
versa). TorchForge's async design keeps GPUs busy but must discard or accept
stale data. NeMo-RL's async mode (`async_grpo_train`) uses importance-sampling
correction and target-weight assignment to handle off-policy data more
explicitly.

---

## 7. Dynamic Sampling & DAPO

### TorchForge: Natural DAPO-style design

TorchForge's continuous-rollout architecture **naturally supports DAPO-style
dynamic sampling** without needing an explicit flag. The design follows DAPO
principles by construction:

1. **Continuous rollouts run independently from training** — if a prompt
   generates all-same-reward responses, the group can be filtered without
   blocking the training loop.

2. **Explicit filtering** (`apps/grpo/main.py:263-291`):
   ```python
   rewards_std = torch.std(torch.tensor(rewards))
   is_low_variance = rewards_std < 1e-3
   drop = (drop_low_variance and is_low_variance) or (drop_truncated and is_truncated)
   if drop:
       del input_ids, episodes
       continue   # skip this group, generate more
   ```
   `drop_low_variance` (default `True`) filters zero-variance groups.
   `drop_truncated` filters overlong responses (DAPO's overlong filtering).

3. **Replay buffer mixes episodes from different prompts** — valid episodes
   flow into the buffer; zero-variance groups never enter.

4. **Both GRPO and DAPO loss functions** are implemented:
   - GRPO (DR-GRPO): `A = R - mean(R)`, `agg_type = "fixed_horizon"`, KL penalty
   - DAPO: `A = (R - mean(R)) / std(R)`, asymmetric clipping, dual-clip for
     negative advantages, `agg_type = "token_mean"`

### NeMo-RL: Explicit dynamic sampling flag

NeMo-RL implements dynamic sampling as an explicit configuration option:

```python
use_dynamic_sampling: bool    # discard prompts with zero-std rewards
batch_multiplier: float       # over-generate by this factor to compensate
dynamic_sampling_max_gen_batches: int   # max retries
```

When enabled, the system generates a larger batch (scaled by
`batch_multiplier`), filters out zero-std prompts, and retries if not enough
valid prompts remain. This is a **synchronous, retry-based** approach compared
to TorchForge's natural continuous approach.

In async mode, filtering is not explicitly implemented — the replay buffer
approach provides some implicit staleness handling but does not filter
zero-variance groups.

---

## 8. Dynamic Batching (Training/Reward)

"Dynamic batching" here refers to **training-side microbatch construction**
that groups sequences by length to minimize padding — not vLLM's inflight
continuous batching for inference.

### TorchForge

TorchForge does **not** implement training-side dynamic batching. Training
batches use fixed-length sequences padded to the maximum length. Variable
sequence lengths are handled by the `loss_mask` which zeros out padding tokens
in the loss computation.

### NeMo-RL

NeMo-RL has a full dynamic batching system in `BatchedDataDict`:

1. **Sequence length sorting**: sorts sequences within each DP shard by length,
   then strides them across microbatches for load balancing.

2. **Token-budget microbatching**: each microbatch is sized to fit within
   `max_tokens_per_microbatch`. Microbatch sizes vary — shorter sequences get
   larger microbatches, longer sequences get smaller ones.

3. **Dynamic shape iteration**: `make_microbatch_iterator_with_dynamic_shapes()`
   yields microbatches truncated to their actual max sequence length, eliminating
   wasted computation on padding.

4. **DP rank consistency**: ensures all DP ranks process the same number of
   iterations despite different microbatch sizes.

This can also be **combined with sequence packing** (mutually exclusive with
dynamic batching) for ~2-3x throughput improvement.

---

## 9. Features Matrix

| Feature | TorchForge | NeMo-RL |
|---------|-----------|---------|
| **Training Backend** | TorchTitan (FSDP/TP) | DTensor (FSDP2) or Megatron Core |
| **Inference Backend** | vLLM (Monarch-wrapped) | vLLM, SGLang, Megatron inference |
| **FP8 Training** | Not supported | Yes (Megatron Core) |
| **FP8 Inference** | Not supported | Yes (vLLM FP8 + KV cache) |
| **Sequence Packing** | `PackedDataset` with FlexAttention (not in GRPO loop) | Full integration (Modified FFD, ~2-3x speedup) |
| **Dynamic Batching (training)** | No | Yes (token-budget microbatching) |
| **Dynamic Sampling (DAPO)** | Natural (continuous rollout design) | Explicit flag + retry |
| **Overlong Filtering** | Yes (`drop_truncated`) | Yes (`overlong_filtering`) |
| **Importance Sampling** | Not explicitly used | Required for FP8 and async |
| **Multi-turn Rollout** | Not apparent | Full support (sync + async) |
| **Colocated Mode** | No (disjoint GPU partitions) | Yes (shared GPUs, memory swapping) |
| **Non-colocated Mode** | Separate Slurm jobs | Separate Ray placement groups |
| **Async Training** | First-class (continuous by design) | Optional (`async_grpo.enabled`) |
| **In-flight Weight Updates** | Not supported | Yes (AREAL/Magistral style) |
| **Gradient Accumulation** | Yes | Yes |
| **Activation Checkpointing** | Via TorchTitan | Via Megatron / DTensor |
| **Algorithms** | GRPO, DAPO | GRPO, DPO, SFT, RM, Distillation |
| **Checkpointing** | TorchStore versioned keys | DCP / HuggingFace / Megatron format |

---

## 10. Summary

### TorchForge Strengths
- Clean, composable abstractions (Episode, TrainBatch, Service, ForgeActor)
- Async-first design: continuous rollouts + replay buffer is architecturally elegant
- Natural DAPO support: dynamic sampling emerges from the architecture
- Replay buffer with resampling enables flexible off-policy training
- Simple mental model: actors communicate via typed RPC

### TorchForge Gaps
- No FP8 support (training or inference)
- No training-side dynamic batching or sequence packing in the training loop
- Weight transfer via TorchStore is less efficient than CUDA IPC or NCCL
- Colocated mode shares nodes but not GPUs (no memory swapping)
- Single inference backend (vLLM only)

### NeMo-RL Strengths
- Performance optimizations: FP8 end-to-end, sequence packing, dynamic batching, CUDA IPC
- True GPU colocation with memory swapping (maximize GPU utilization)
- Multiple backends: DTensor/Megatron for training, vLLM/SGLang/Megatron for inference
- Importance sampling correction for off-policy robustness
- Multi-turn rollout support
- Production-ready with multiple algorithms

### NeMo-RL Gaps
- More complex codebase; async mode uses threading inside Ray actors
- Synchronous mode is a lockstep pipeline (idle GPUs during other phases)
- Replay buffer is consume-once (no resampling)
- Dynamic sampling requires explicit configuration and retry logic
- Async GRPO does not support colocated mode
