# Interactive GRPO Quick Start

This guide explains how to run GRPO interactively using the **Coordinator on Compute Node** pattern.

## Quick Start

The easiest way to start is using the coordinator script. This sets up a containerized environment on a compute node that can launch other Slurm jobs.

```bash
cd /lustre/fs1/portfolios/coreai/projects/coreai_dlalgo_nemorl/users/zhiyul/benchmark-rl/torchforge

# Start the interactive coordinator session
bash interactive_slurm_coordinator.sh
```

Once inside the session (you will see a new shell prompt), you can start training:

```bash
# Run the interactive config (uses Qwen 32B)
python -m apps.grpo.main --config experimental/slurm/qwen3_32b_slurm_launcher.yaml
```

## Why this Design? (Recursive Slurm)

You might wonder why we need a "Coordinator Node" and why we are doing "Slurm inside a container".

### The Challenge
GRPO is a complex distributed algorithm. It requires:
1.  A **Coordinator** process (the "brain") to manage the training loop, generate data, and update the policy.
2.  **Worker** processes (the "muscle") to run vLLM for generation and TorchTitan for training, often across multiple GPUs or nodes.

### The Solution: Coordinator on Compute Node
We cannot run the Coordinator on a login node because it's computationally heavy and long-running. We must run it on a compute node.

However, the Coordinator needs to launch Workers. In a Slurm cluster, the standard way to launch workers is via `sbatch` or `srun`.

### "Recursive Slurm"
This leads to a unique setup:
1.  **Outer Layer**: We use `salloc` (via `./interactive_slurm_coordinator.sh`) to get a compute node and launch our **Coordinator Container**.
2.  **Inner Layer**: Inside this container, we mount the host's Slurm binaries and sockets. This allows the Coordinator process *inside the container* to run `sbatch` commands.
3.  **Result**: The Coordinator submits new Slurm jobs to the cluster to spawn its Workers.

Think of it as **"Slurm inside a container controlling Slurm outside"**.

```mermaid
graph TD
    User[User on Login Node] -->|Runs Script| Alloc[salloc: Allocates Compute Node A]
    Alloc -->|Launches| Container[Coordinator Container]
    
    subgraph "Compute Node A"
        Container
        Coord[Coordinator Process]
    end
    
    Container -->|Mounts| SlurmSock[Slurm Socket / Binaries]
    Coord -->|Calls sbatch| SlurmSock
    
    SlurmSock -->|Submits Job| Scheduler[Slurm Scheduler]
    
    Scheduler -->|Launches| Worker1[Worker Node B (vLLM)]
    Scheduler -->|Launches| Worker2[Worker Node C (Trainer)]
```

## Usage Guide

### 1. Interactive Shell (Recommended)
Run the script without arguments to get a shell inside the coordinator container. This is best for debugging and development.

```bash
./interactive_slurm_coordinator.sh
```
*Inside the session:*
```bash
# Edit config if needed
vim experimental/slurm/qwen3_32b_slurm_launcher.yaml

# Run training
python -m apps.grpo.main --config experimental/slurm/qwen3_32b_slurm_launcher.yaml
```

### 2. Direct Run
You can pass a config file to run it immediately without dropping into a shell.

```bash
./interactive_slurm_coordinator.sh experimental/slurm/qwen3_32b_slurm_launcher.yaml
```

## Key Configuration

To make this work, your YAML config must use the `slurm` launcher, not `local` or `torchrun`.

```yaml
# In your experimental/slurm/qwen3_32b_slurm_launcher.yaml
provisioner:
  launcher: slurm  # <--- CRITICAL: Tells coordinator to submit sbatch jobs
  ...
```

## Troubleshooting

### "sbatch: command not found"
If you see this inside the container, the Slurm mounts failed. Ensure `./interactive_slurm_coordinator.sh` is mounting `/cm/shared/apps/slurm` and the Munge socket correctly.

### "Job pending"
The Coordinator submits new jobs for the workers. If the cluster is busy, your worker jobs might sit in `PENDING` state. Open a separate terminal on the login node and run `squeue -u $USER` to check the status of the worker jobs.

### "GPU Keeper"
The coordinator node itself has 1 GPU allocated (to keep the allocation alive in the `interactive` partition). You will see a background process "GPU Keeper" running to prevent the node from being reclaimed for idleness. This is normal.
