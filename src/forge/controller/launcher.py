# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Launcher specific logic (i.e. SLURM, k8s when supported, etc.)"""

import atexit
import logging
import os
import socket
import subprocess
import sys
import time
import math

from forge.controller.base import BaseLauncher
from forge.types import Launcher, LauncherConfig
from monarch._rust_bindings.monarch_hyperactor.channel import ChannelTransport
from monarch._rust_bindings.monarch_hyperactor.config import configure
from monarch._src.actor.bootstrap import attach_to_workers
from monarch.actor import ProcMesh
from monarch.job import JobState, JobTrait, SlurmJob

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


class ContainerSlurmJob(SlurmJob):
    """Extended SlurmJob that supports container options for srun."""

    def __init__(self, *args, container_options=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._container_options = container_options or []

    def _submit_slurm_job(self, num_nodes: int) -> str:
        """Submit a SLURM job with container support."""
        unique_job_name = f"{self._job_name}_{os.getpid()}"

        # Create log directory if it doesn't exist
        os.makedirs(self._log_dir, exist_ok=True)

        log_path_out = os.path.join(self._log_dir, f"slurm_%j_{unique_job_name}.out")
        log_path_err = os.path.join(self._log_dir, f"slurm_%j_{unique_job_name}.err")

        python_command = (
            f'import os, socket; '
            f'from monarch.actor import run_worker_loop_forever; '
            f'os.makedirs(os.environ.get("XDG_RUNTIME_DIR", f"/tmp/runtime-{{os.getuid()}}"), exist_ok=True); '
            f'hostname = socket.gethostname(); '
            f'run_worker_loop_forever(address=f"tcp://{{hostname}}:{self._port}", ca="trust_all_connections")'
        )

        # Build SBATCH directives
        sbatch_directives = [
            "#!/bin/bash",
            f"#SBATCH --job-name={unique_job_name}",
            f"#SBATCH --ntasks-per-node={self._ntasks_per_node}",
            f"#SBATCH --nodes={num_nodes}",
            f"#SBATCH --output={log_path_out}",
            f"#SBATCH --error={log_path_err}",
        ]

        if self._time_limit is not None:
            sbatch_directives.append(f"#SBATCH --time={self._time_limit}")

        if self._gpus_per_node is not None:
            sbatch_directives.append(f"#SBATCH --gpus-per-node={self._gpus_per_node}")

        if self._cpus_per_task is not None:
            sbatch_directives.append(f"#SBATCH --cpus-per-task={self._cpus_per_task}")

        if self._mem is not None:
            sbatch_directives.append(f"#SBATCH --mem={self._mem}")

        if self._exclusive:
            sbatch_directives.append("#SBATCH --exclusive")

        if self._partition is not None:
            sbatch_directives.append(f"#SBATCH --partition={self._partition}")

        # Use --export=NONE so worker jobs inherit NO env vars from the
        # coordinator's srun step (avoids SLURM_CPUS_PER_TASK, SLURM_CPU_BIND,
        # XDG_RUNTIME_DIR, HOME conflicts).  Forward only what workers need.
        sbatch_directives.append("#SBATCH --export=NONE")
        # Cluster TRES policy allocates cpu=32 per task based on --gres=gpu:8.
        # Explicitly request --cpus-per-task=32 so SLURM_CPUS_PER_TASK matches
        # SLURM_TRES_PER_TASK and srun doesn't abort with a conflict error.
        sbatch_directives.append("#SBATCH --cpus-per-task=32")

        # Add non-container slurm args as directives, skipping 'export'
        # (we handle it above with --export=NONE).
        for arg in self._slurm_args:
            if arg.startswith("-") and not arg.startswith("--export"):
                sbatch_directives.append(f"#SBATCH {arg}")

        # Env vars to forward from coordinator → workers at submission time.
        _FORWARD_VARS = [
            "HF_HOME",
            "HF_TOKEN",
            "HUGGING_FACE_HUB_TOKEN",
            "WANDB_API_KEY",
            "WANDB_ENTITY",
            "WANDB_PROJECT",
            "HYPERACTOR_MESSAGE_DELIVERY_TIMEOUT_SECS",
            "HYPERACTOR_CODEC_MAX_FRAME_LENGTH",
            "NCCL_SOCKET_IFNAME",
            "NCCL_IB_DISABLE",
            "NCCL_DEBUG",
        ]
        env_block = "\n".join(
            f"export {var}={os.environ[var]!r}"
            for var in _FORWARD_VARS
            if var in os.environ
        )

        batch_script = "\n".join(sbatch_directives)

        # Set up per-node dirs and forward env vars, then launch workers.
        container_opts = " ".join(self._container_options)
        srun_cmd = (
            f"{env_block}\n"
            "export XDG_RUNTIME_DIR=/tmp/runtime-$(id -u)\n"
            "export FLASHINFER_WORKSPACE_DIR=/tmp/flashinfer-$(id -u)\n"
            "mkdir -p \"$XDG_RUNTIME_DIR\" \"$FLASHINFER_WORKSPACE_DIR\"\n"
            f"srun --cpu-bind=none {container_opts} {self._python_exe} -c '{python_command}'\n"
        )
        batch_script += f"\n{srun_cmd}"

        logger.info(f"Submitting SLURM job with {num_nodes} nodes")
        logger.debug(f"Batch script:\n{batch_script}")

        try:
            result = subprocess.run(
                ["sbatch"],
                input=batch_script,
                capture_output=True,
                text=True,
                check=True,
            )

            # Parse the job ID from sbatch output
            job_id = None
            for line in result.stdout.strip().split("\n"):
                if "Submitted batch job" in line:
                    job_id = line.split()[-1]
                    break

            if not job_id:
                raise RuntimeError(
                    f"Failed to parse job ID from sbatch output: {result.stdout}"
                )

            logger.info(
                f"SLURM job {job_id} submitted. Logs will be written to: {self._log_dir}/slurm_{job_id}_{unique_job_name}.out"
            )
            return job_id

        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to submit SLURM job: {e.stderr}") from e


JOB_NAME_KEY = "job_name"
LAUNCHER_KEY = "launcher"


def get_meshes_from_config(cfg: LauncherConfig) -> dict[str, int]:
    """Extract mesh requirements from launcher config.

    Args:
        cfg: The launcher configuration

    Returns:
        Dictionary mapping mesh names to number of hosts required
    """
    meshes: dict[str, int] = {}

    # Add services that need remote hosts
    # When replicas_per_host > 1, multiple replicas share a single node
    for service_name, service_cfg in cfg.services.items():
        hosts = getattr(service_cfg, "hosts", None)
        if hosts and hosts > 0:
            base_mesh_name = service_cfg.mesh_name or service_name
            num_replicas = service_cfg.num_replicas
            replicas_per_host = getattr(service_cfg, "replicas_per_host", 1) or 1
            num_host_meshes = math.ceil(num_replicas / replicas_per_host)
            for node_idx in range(num_host_meshes):
                mesh_name = f"{base_mesh_name}_{node_idx}"
                meshes[mesh_name] = hosts

    # Add actors that need remote hosts
    for actor_name, actor_cfg in cfg.actors.items():
        hosts = getattr(actor_cfg, "hosts", None)
        if hosts and hosts > 0:
            mesh_name = actor_cfg.mesh_name or actor_name
            meshes[mesh_name] = hosts

    return meshes


class Slurmlauncher(BaseLauncher):
    def __init__(
        self,
        cfg: LauncherConfig,
    ):
        self.cfg = cfg

    async def initialize(self) -> tuple[JobTrait, JobState]:
        """Initialize the launcher and create a single SlurmJob for all resources.

        This pre-allocates all meshes defined in the config in one Slurm job.

        Returns:
            A tuple of (job, job_state) containing the SlurmJob handle and its state.
        """
        # Collect all mesh requirements from config
        meshes = get_meshes_from_config(self.cfg)

        # If no remote resources needed, skip job creation
        if not meshes:
            return

        # Build slurm_args from config and extract special options
        slurm_args_dict = dict(self.cfg.slurm_args.items())
        time_limit = slurm_args_dict.pop("time", "72:00:00")  # Extract time, default 72h

        # Extract container options (these go to srun, not sbatch)
        container_image = slurm_args_dict.pop("container-image", None)
        container_mounts = slurm_args_dict.pop("container-mounts", None)

        # Build container options for srun
        container_options = []
        if container_image:
            container_options.append(f"--container-image={container_image}")
        if container_mounts:
            container_options.append(f"--container-mounts={container_mounts}")

        # Remaining args go to sbatch
        slurm_args = [f"--{key}={value}" for key, value in slurm_args_dict.items()]

        # Create a single SlurmJob with all meshes
        logger.info(f"Creating SlurmJob with meshes: {meshes}")
        if container_options:
            logger.info(f"Using container options: {container_options}")

        job = ContainerSlurmJob(
            meshes=meshes,  # e.g., {"generator_0": 1, "generator_1": 1, "trainer": 2}
            slurm_args=slurm_args,
            container_options=container_options,
            job_name=self.cfg.job_name + "_workers" or "forge_job",
            ntasks_per_node=1,  # 1 task per node to get all GPUs
            time_limit=time_limit,  # Use time from config
            gpus_per_node=self.cfg.gpus_per_node,
            cpus_per_task=self.cfg.cpus_per_task,
            mem=self.cfg.mem,
            exclusive=True,  # Request exclusive access to ensure all GPUs available
        )

        # Apply the job to allocate resources
        logger.info("Submitting SlurmJob...")
        job.apply()
        logger.info("SlurmJob submitted, waiting for allocation...")

        # Register cleanup handler
        atexit.register(job.kill)

        # Wait for job allocation
        logger.info("Getting job state (this will block until nodes are allocated)...")
        job_state = job.state(cached_path=None)

        logger.info("SlurmLauncher initialization complete.")
        return job, job_state

    async def remote_setup(self, procs: ProcMesh) -> None:
        return


def _expand_slurm_nodelist(nodelist: str) -> list[str]:
    """Expand SLURM_JOB_NODELIST to a list of hostnames.

    Tries scontrol first, falls back to basic parsing if not available.
    Handles formats like: 'node001', 'node[001-003]', 'node[001,003,005]'
    """
    # Try scontrol if available (preferred method)
    try:
        result = subprocess.run(
            ["scontrol", "show", "hostnames", nodelist],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode == 0:
            hostnames = [h.strip() for h in result.stdout.strip().split("\n") if h.strip()]
            return hostnames
    except FileNotFoundError:
        # scontrol not available (e.g., in container), fall back to manual parsing
        logger.warning("scontrol not found, using fallback nodelist parser")
        pass

    # Fallback: Basic parser for common formats
    import re

    # Handle single node: 'pool0-01102'
    if "[" not in nodelist:
        return [nodelist.strip()]

    # Handle range format: 'node[001-003]' or 'pool0-[01102-01103]'
    match = re.match(r"^(.*)\[(\d+)-(\d+)\](.*)$", nodelist)
    if match:
        prefix, start, end, suffix = match.groups()
        width = len(start)  # Preserve leading zeros
        hostnames = [f"{prefix}{str(i).zfill(width)}{suffix}" for i in range(int(start), int(end) + 1)]
        return hostnames

    # Handle list format: 'node[001,003,005]'
    match = re.match(r"^(.*)\[([\d,]+)\](.*)$", nodelist)
    if match:
        prefix, nums, suffix = match.groups()
        hostnames = [f"{prefix}{num}{suffix}" for num in nums.split(",")]
        return hostnames

    # If all parsing fails, raise error
    raise RuntimeError(
        f"Failed to parse SLURM_JOB_NODELIST: '{nodelist}'. "
        "Format not recognized and scontrol is not available."
    )


class _SlurmEnvJobTrait(JobTrait):
    """Minimal JobTrait for slurm_env launcher; kill() terminates worker subprocess."""

    def __init__(self, worker_proc: subprocess.Popen | None):
        super().__init__()
        self._worker_proc = worker_proc

    def _state(self) -> JobState:
        raise RuntimeError("_SlurmEnvJobTrait does not provide state")

    def _create(self, client_script):
        pass

    def can_run(self, spec: JobTrait) -> bool:
        return False

    def _kill(self):
        if self._worker_proc is not None and self._worker_proc.poll() is None:
            self._worker_proc.terminate()
            try:
                self._worker_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._worker_proc.kill()


class SlurmEnvLauncher(BaseLauncher):
    """Use the *current* SLURM allocation (no sbatch). For running inside a SLURM job/container.

    Reads SLURM_JOB_NODELIST, starts Monarch workers on all nodes via srun, then connects
    and returns a JobState. The allocation must already exist (e.g. srun -N4 -n1 ...).
    """

    def __init__(self, cfg: LauncherConfig):
        self.cfg = cfg
        self._monarch_port = 22222
        self._worker_proc: subprocess.Popen | None = None

    async def initialize(self) -> tuple[JobTrait, JobState]:
        configure(default_transport=ChannelTransport.TcpWithHostname)
        nodelist = os.environ.get("SLURM_JOB_NODELIST")
        if not nodelist:
            raise RuntimeError(
                "SLURM_JOB_NODELIST is not set. Use slurm_env launcher only inside a SLURM allocation "
                "(e.g. srun -N4 -n1 ... or sbatch with your own script)."
            )
        hostnames = _expand_slurm_nodelist(nodelist)
        num_nodes = len(hostnames)
        logger.info("SlurmEnvLauncher: current allocation has %d nodes", num_nodes)

        # Exclude the coordinator node from the worker pool.
        # The coordinator runs main.py (trainer + CPU actors) locally; it must not also
        # host a remote service mesh or its GPUs will be double-allocated.
        coordinator_hostname = socket.gethostname()
        remote_hostnames = [h for h in hostnames if h != coordinator_hostname]
        logger.info(
            "SlurmEnvLauncher: coordinator=%s, remote nodes=%s",
            coordinator_hostname,
            remote_hostnames,
        )

        meshes = get_meshes_from_config(self.cfg)
        if not meshes:
            raise RuntimeError("No meshes require hosts; use launcher: slurm or no provisioner.")
        total_slots = sum(meshes.values())
        if len(remote_hostnames) < total_slots:
            raise RuntimeError(
                f"Current allocation has {len(remote_hostnames)} remote node(s) (excluding coordinator "
                f"'{coordinator_hostname}') but config requires {total_slots} host slots "
                f"(meshes: {meshes}). Allocate at least {total_slots + 1} nodes total."
            )

        # Determine whether Monarch workers are already running.
        # When the outer srun has NTASKS > 1, non-coordinator ranks (1+) run the
        # Monarch worker loop directly inside their container task.  In that case
        # we skip the inner srun entirely — the workers are already alive and have
        # the correct Python environment (same container image).
        # When NTASKS == 1 (coordinator is the only srun task, e.g. sbatch), we
        # fall back to spawning workers via an inner srun step.
        ntasks = int(os.environ.get("SLURM_NTASKS", "1"))
        workers_pre_started = ntasks > 1

        if workers_pre_started:
            self._worker_proc = None
            sleep_secs = max(5, num_nodes)
            logger.info(
                "Workers pre-started by outer srun (SLURM_NTASKS=%d). "
                "Waiting %ds for them to bind on port %d ...",
                ntasks, sleep_secs, self._monarch_port,
            )
            time.sleep(sleep_secs)
        else:
            # Spawn Monarch workers on all nodes via an inner srun step.
            python_exe = os.environ.get("MONARCH_PYTHON", "python")
            worker_cmd = (
                f"import socket; from monarch.actor import run_worker_loop_forever; "
                f"hostname = socket.gethostname(); "
                f'run_worker_loop_forever(address=f"tcp://{{hostname}}:{self._monarch_port}", ca="trust_all_connections")'
            )
            worker_srun_cmd = ["srun", "--mpi=none", "-n", str(num_nodes), python_exe, "-c", worker_cmd]
            logger.info("Starting Monarch workers via: %s", " ".join(worker_srun_cmd))
            self._worker_proc = subprocess.Popen(
                worker_srun_cmd,
                env=os.environ.copy(),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            sleep_secs = max(5, num_nodes)
            logger.info("Waiting %ds for Monarch workers to bind on port %d ...", sleep_secs, self._monarch_port)
            time.sleep(sleep_secs)
            rc = self._worker_proc.poll()
            if rc is not None:
                out = b""
                try:
                    out = self._worker_proc.stdout.read()
                except Exception:
                    pass
                raise RuntimeError(
                    f"Monarch workers exited early (rc={rc}). Output:\n{out.decode(errors='replace')[:2000]}"
                )
            logger.info("Monarch worker srun still running (pid=%d), proceeding to attach", self._worker_proc.pid)

        # Partition remote hostnames (excluding coordinator) among meshes in order
        hosts_by_mesh: dict[str, list[str]] = {}
        idx = 0
        for mesh_name, num_hosts in meshes.items():
            hosts_by_mesh[mesh_name] = remote_hostnames[idx : idx + num_hosts]
            idx += num_hosts
        workers_by_mesh = {
            name: [f"tcp://{h}:{self._monarch_port}" for h in hosts]
            for name, hosts in hosts_by_mesh.items()
        }
        host_meshes = {}
        for name, workers in workers_by_mesh.items():
            logger.info("Attaching to workers for mesh '%s': %s", name, workers)
            # Verify workers are still alive right before attaching (only when we
            # own the worker subprocess; pre-started workers have no proc handle)
            if self._worker_proc is not None:
                rc = self._worker_proc.poll()
                if rc is not None:
                    out = b""
                    try:
                        out = self._worker_proc.stdout.read()
                    except Exception:
                        pass
                    raise RuntimeError(
                        f"Monarch worker srun died (rc={rc}) before attach_to_workers for mesh '{name}'. "
                        f"Output:\n{out.decode(errors='replace')[:2000]}"
                    )
            host_meshes[name] = attach_to_workers(
                name=name,
                ca="trust_all_connections",
                workers=workers,
            )
            logger.info("Attached to mesh '%s' successfully", name)
        job_state = JobState(host_meshes)
        job_trait = _SlurmEnvJobTrait(self._worker_proc)
        atexit.register(job_trait.kill)
        logger.info("SlurmEnvLauncher: connected to %d meshes", len(host_meshes))
        return job_trait, job_state

    async def remote_setup(self, procs: ProcMesh) -> None:
        return


def get_launcher(cfg: LauncherConfig | None = None) -> BaseLauncher | None:
    if not cfg:
        return None
    if cfg.launcher == Launcher.SLURM:
        return Slurmlauncher(cfg)
    if cfg.launcher == Launcher.SLURM_ENV:
        return SlurmEnvLauncher(cfg)
    if cfg.launcher == Launcher.MAST:
        try:
            from forge.fb.mast_launcher import MastLauncher

            return MastLauncher(cfg)
        except ImportError as err:
            raise ValueError("MAST is not available, cannot launch MAST jobs.") from err

    else:
        raise ValueError(f"Unsupported config provided, got {cfg}")
