# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import logging
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field, fields

import torch
from forge.controller import ForgeActor
from forge.observability.metrics import record_metric, Reduce
from forge.observability.perf_tracker import Tracer
from forge.rl.loss import compute_logprobs, create_shifted_targets
from monarch.actor import current_rank, current_size, endpoint
from torch.distributed.tensor import DTensor
from torchtitan.config.job_config import (
    Checkpoint,
    Comm,
    Compile,
    Model,
    Parallelism,
    Training,
)
from torchtitan.experiments.forge.engine import ForgeEngine
from torchtitan.experiments.forge.job_config import ForgeJobConfig

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


@dataclass
class ReferenceModel(ForgeActor):
    """
    A reference model actor for reinforcement learning (RL) training.

    Based on TorchTitan's engine architecture, this actor provides a
    frozen model that only runs forward passes without gradient
    computation. It is typically used to maintain algorithmic
    consistency in policy optimization methods such as GRPO
    (Group Relative Policy Optimization) or PPO (Proximal Policy
    Optimization), where it serves as a fixed reference point to
    compute KL divergence penalties against the training policy.

    The reference model is loaded from a checkpoint and runs in
    evaluation mode with inference_mode enabled to optimize memory and
    compute efficiency.

    Attributes:

        model (Model): Model configuration (architecture, vocab size,
        etc.)
        parallelism (Parallelism): Parallelism strategy configuration
        (TP, PP, CP, DP)
        checkpoint (Checkpoint): Checkpoint loading configuration
        compile (Compile): Torch compilation settings
        comm (Comm): Communication backend configuration
        training (Training): Training-related settings (dtype, garbage
        collection, etc.)
        micro_batch_size (int): Number of sequences to process per
        forward pass. Reduces peak memory by avoiding materializing
        the full [group_size, seq_len, vocab_size] logits tensor.
        Default 1 (safest for large models).
    """

    # Refer to titan JobConfig for enabling more ForgeEngine configuration
    model: Model = field(default_factory=Model)
    parallelism: Parallelism = field(default_factory=Parallelism)
    checkpoint: Checkpoint = field(default_factory=Checkpoint)
    compile: Compile = field(default_factory=Compile)
    comm: Comm = field(default_factory=Comm)
    training: Training = field(
        default_factory=Training
    )  # Needed in order to set attrs like dtype, garbage collection freq, etc.
    micro_batch_size: int = 1

    # Populated in setup
    # TODO: Commented out since engine_config parsing extracts from class members
    # engine: ForgeEngine | None = None

    def __post_init__(self):
        """Initializes config types and env variables."""
        super().__init__()

        # Instantiate dict fields (skip primitives like micro_batch_size)
        for f in fields(self):
            attr = getattr(self, f.name)
            if isinstance(attr, Mapping):
                setattr(self, f.name, f.type(**attr))
            elif isinstance(attr, (int, float, bool, str)):
                continue
            elif not isinstance(attr, f.type):
                raise TypeError(
                    f"{f.name} should be a {f.type} type or a dict like object"
                )

        self.step = 0
        self.rank = current_rank().rank
        self.size = math.prod(current_size().values())

        self.compute_logprobs = compute_logprobs
        if self.compile.enable:
            self.compute_logprobs = torch.compile(self.compute_logprobs)

        env = {
            "RANK": str(self.rank),
            "LOCAL_RANK": str(self.rank),
            "LOCAL_WORLD_SIZE": str(self.size),
            "GROUP_RANK": str(self.size),
            "GROUP_WORLD_SIZE": str(self.size),
            "ROLE_RANK": str(self.rank),
            "ROLE_WORLD_SIZE": str(self.size),
            "ROLE_NAME": "rank",
            "WORLD_SIZE": str(self.size),
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
        os.environ.update(env)

    _NON_ENGINE_FIELDS = frozenset({"micro_batch_size"})

    @endpoint
    async def setup(self):
        engine_config = {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if f.name not in self._NON_ENGINE_FIELDS
        }
        engine_config = ForgeJobConfig(**engine_config)
        engine_config.checkpoint.folder = (
            ""  # hardcode to empty to force load from initial_load_path
        )
        self.engine = ForgeEngine(engine_config)
        self.engine.checkpointer.load()

        self.model = self.engine.model_parts[0]  # No pipeline parallelism yet
        self.model.eval()

    @endpoint
    async def forward(
        self, input_ids: torch.Tensor, return_logprobs: bool = True
    ) -> torch.Tensor:
        """
        Args:
            input_ids (torch.Tensor): input token ids with shape [group_size, seq_len].
            return_logprobs (bool): whether to return log probabilities instead of raw logits.

            return_logprobs flag significantly impacts the amount of data transferred to the caller:
            - When False: Returns logits with shape [group_size, seq_len, vocab_size].
              This includes the full vocabulary distribution for each token position.

            - When True: Returns log probabilities with shape [group_size, seq_len].
              Prompt positions will have logprobs = 0.

        Micro-batching:
            When micro_batch_size < group_size, the forward pass is chunked to avoid
            materializing the full [group_size, seq_len, vocab_size] logits tensor.
            For Qwen3-32B (vocab=151k), a single group_size=16 batch produces ~37 GiB
            of fp32 logits per TP shard — chunking keeps peak memory bounded.
        """
        record_metric("reference_perf/forward/count_forward_passes", 1, Reduce.SUM)

        t = Tracer("reference_perf/forward", timer="gpu", track_memory=True)
        t.start()
        self.engine.gc_handler.run(self.step)

        parallel_dims = self.engine.parallel_dims
        input_ids = input_ids.to("cuda")

        if parallel_dims.pp_enabled:
            raise NotImplementedError("PP not implemented yet")

        B = input_ids.shape[0]
        mbs = min(self.micro_batch_size, B)
        all_results = []

        with self.engine.train_context(None):
            with self.engine.maybe_enable_amp:
                with torch.inference_mode():
                    for start in range(0, B, mbs):
                        chunk_ids = input_ids[start : start + mbs]
                        logits = self.model(chunk_ids)

                        if isinstance(logits, DTensor):
                            logits = logits.full_tensor()

                        if return_logprobs:
                            target_ids = create_shifted_targets(chunk_ids)
                            chunk_out, _ = self.compute_logprobs(
                                logits, target_ids
                            )
                        else:
                            chunk_out = logits

                        all_results.append(chunk_out)
                        del logits

        out = torch.cat(all_results, dim=0) if len(all_results) > 1 else all_results[0]

        self.step += 1
        t.stop()
        return out
