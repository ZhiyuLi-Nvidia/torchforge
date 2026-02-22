# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Callable

import torch
import torchstore as ts
from forge.actors._torchstore_utils import get_param_key
from forge.api.trainer import ParallelismConfig, TrainerConfig, TrainerStatus
from forge.controller import ForgeActor
from forge.data.utils import batch_to_device
from forge.observability.metrics import record_metric, Reduce
from forge.observability.perf_tracker import Tracer
from forge.rl.loss import create_shifted_targets
from forge.types import TrainBatch
from monarch.actor import endpoint
from torch import Tensor
from torch.distributed.checkpoint._nested_dict import flatten_state_dict
from torch.distributed.checkpoint.state_dict import get_model_state_dict
from torchtitan.config.job_config import (
    ActivationCheckpoint,
    Checkpoint,
    Comm,
    Compile,
    Job,
    LRScheduler,
    MemoryEstimation,
    Model,
    Optimizer,
    Parallelism,
    Quantize,
    Training,
)
from torchtitan.experiments.forge.engine import ForgeEngine
from torchtitan.experiments.forge.job_config import ForgeJobConfig

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

@dataclass
class TitanTrainer(ForgeActor):
    """A generic trainer actor implementation built on top of TorchTitan.

    Built on top of TorchTitan's training engine, this actor provides a complete training
    loop for reinforcement learning. It performs forward and backward passes with gradient
    computation, optimization steps, and checkpoint management. Unlike the ReferenceModel
    actor which only runs forward passes, RLTrainer actively updates the policy model
    parameters through gradient descent.

    The trainer supports the same distributed training strategies that TorchTitan does,
    including but not limited to, tensor parallelism, data parallelism, and FSDP
    (Fully Sharded Data Parallel). It is typically used in conjunction with ReferenceModel
    for policy optimization algorithms like GRPO (Group Relative Policy Optimization),
    where it optimizes the policy against a loss that includes KL divergence penalties
    from the reference model.

    The trainer handles:
    - Forward and backward propagation with automatic mixed precision (AMP)
    - Optimizer steps with learning rate scheduling
    """

    job: Job = field(default_factory=Job)
    model: Model = field(default_factory=Model)
    optimizer: Optimizer = field(default_factory=Optimizer)
    lr_scheduler: LRScheduler = field(default_factory=LRScheduler)
    training: Training = field(default_factory=Training)
    parallelism: Parallelism = field(default_factory=Parallelism)
    checkpoint: Checkpoint = field(default_factory=Checkpoint)
    activation_checkpoint: ActivationCheckpoint = field(
        default_factory=ActivationCheckpoint
    )
    compile: Compile = field(default_factory=Compile)
    quantize: Quantize = field(default_factory=Quantize)
    comm: Comm = field(default_factory=Comm)
    memory_estimation: MemoryEstimation = field(default_factory=MemoryEstimation)
    # Non JobConfig-related fields
    loss: Callable = lambda logits, **targets: logits
    state_dict_key: str = "model_state_dict"

    def __post_init__(self):
        super().__init__()

        for f in fields(self):
            attr = getattr(self, f.name)
            if isinstance(attr, Mapping):
                setattr(self, f.name, f.type(**attr))
            elif not isinstance(attr, f.type):
                raise TypeError(
                    f"{f.name} should be a {f.type} type or a dict like object"
                )

        self.step = 1  # fragile contract.
        self.num_training_steps = self.training.steps
        self.gradient_accumulation_steps = 1
        self._accumulated_microbatches = 0
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        logger.info("Compiling loss")
        self.loss = torch.compile(self.loss)

    @endpoint
    async def setup(self):
        # TODO: update ForgeEngine to not use ForgeJobConfig
        engine_config = {f.name: getattr(self, f.name) for f in fields(self)}
        for key in {
            "loss",
            "state_dict_key",
        }:
            engine_config.pop(key)  # Not part of job config
        self.engine = ForgeEngine(ForgeJobConfig(**engine_config))
        self.engine.checkpointer.load(step=self.step)
        self.engine.optimizers.zero_grad()

    def forward_backward(self, batch: TrainBatch, grad_accum_steps: int = 1) -> Tensor:
        """Run forward and backward pass on a (micro-)batch.

        Args:
            batch: Training batch or micro-batch slice.
            grad_accum_steps: Total number of gradient accumulation steps.
                Loss is divided by this value before backward so that accumulated
                gradients equal the full-batch gradient.
        """
        model_parts = self.engine.model_parts
        parallel_dims = self.engine.parallel_dims
        optional_context_parallel_ctx = None

        batch.loss_inputs["target_ids"] = create_shifted_targets(
            batch.model_inputs["tokens"], batch.loss_inputs.get("loss_mask")
        )

        if parallel_dims.pp_enabled:
            raise NotImplementedError("PP not implemented yet")
        else:
            with self.engine.train_context(optional_context_parallel_ctx):
                assert len(model_parts) == 1
                with self.engine.maybe_enable_amp:
                    logits = model_parts[0](**batch.model_inputs)
                    loss_output = self.loss(logits, **batch.loss_inputs)
                    loss = loss_output.loss
                    if grad_accum_steps > 1:
                        loss = loss / grad_accum_steps

                # Record metrics from loss output
                for metric in loss_output.metrics:
                    value = (
                        metric.value.item()
                        if isinstance(metric.value, torch.Tensor)
                        else metric.value
                    )
                    record_metric(metric.key, value, metric.reduction, metric.timestamp)

                del logits, loss_output.metrics
                loss.backward()
        self._accumulated_microbatches += 1
        return loss

    def _slice_batch(self, batch: TrainBatch, start: int, end: int) -> TrainBatch:
        """Slice a TrainBatch along the batch dimension."""
        return TrainBatch(
            model_inputs={
                k: v[start:end] if isinstance(v, Tensor) else v
                for k, v in batch.model_inputs.items()
            },
            loss_inputs={
                k: v[start:end] if isinstance(v, Tensor) else v
                for k, v in batch.loss_inputs.items()
            },
        )

    @endpoint
    async def train_step(self, batches: list[TrainBatch]) -> float:
        t = Tracer("rl_trainer_perf/step", timer="gpu", track_memory=True)
        t.start()

        self.engine.gc_handler.run(self.step)
        batch = batches[self.engine.dp_rank]
        batch_to_device(batch.model_inputs, self.engine.device)
        batch_to_device(batch.loss_inputs, self.engine.device)

        B = batch.model_inputs["tokens"].shape[0]
        mbs = self.training.local_batch_size
        num_micro_batches = (B + mbs - 1) // mbs

        if num_micro_batches > 1:
            logger.info(
                "Gradient accumulation: %d sequences, micro-batch %d, "
                "%d accumulation steps",
                B, mbs, num_micro_batches,
            )
            total_loss = torch.tensor(0.0, device=self.engine.device)
            for start in range(0, B, mbs):
                end = min(start + mbs, B)
                micro_batch = self._slice_batch(batch, start, end)
                loss = self.forward_backward(micro_batch, num_micro_batches)
                total_loss = total_loss + loss.detach()
                del micro_batch
            loss = total_loss
        else:
            loss = self.forward_backward(batch)

        torch.distributed.all_reduce(loss)

        t.step("forward_backward")

        current_lr = self.engine.lr_schedulers.schedulers[0].get_last_lr()[0]
        record_metric("rl_trainer/learning_rate", current_lr, Reduce.MIN)

        self.engine.optimizers.step()
        self.engine.optimizers.zero_grad()
        self.engine.lr_schedulers.step()
        self._accumulated_microbatches = 0
        self.step += 1
        t.step("optimizer_step")

        loss = loss.detach().item()
        record_metric("rl_trainer/loss", loss, Reduce.MEAN)

        self.engine.checkpointer.save(
            curr_step=self.step,
            last_step=self.step == self.num_training_steps,
        )
        t.step("save_checkpoint")
        t.stop()
        return loss

    @endpoint
    async def get_config(self) -> TrainerConfig:
        """Get static trainer and model configuration.

        Returns configuration information that doesn't change during training.
        For runtime state like current step, use get_status() instead.

        Returns:
            TrainerConfig containing model name, model_config, and parallelism settings

        """
        parallel_dims = self.engine.parallel_dims
        parallelism = ParallelismConfig(
            dp_degree=parallel_dims.dp_shard * parallel_dims.dp_replicate,
            tp_degree=parallel_dims.tp,
            pp_degree=parallel_dims.pp,
            cp_degree=parallel_dims.cp,
            ep_degree=parallel_dims.ep,
            world_size=parallel_dims.world_size,
            dp_rank=self.engine.dp_rank,
            tp_rank=parallel_dims.tp_coord,
            device=str(self.engine.device),
        )
        return TrainerConfig(
            model_name=self.model.name,
            model_config=self.model.model_dump(),
            parallelism=parallelism,
        )

    @endpoint
    async def get_status(self) -> TrainerStatus:
        """Get current runtime status of the trainer.

        Returns dynamic information about the trainer's current state that changes
        during training.

        Returns:
            TrainerStatus containing current step and accumulated batch count

        """
        return TrainerStatus(
            step=self.step,
            accumulated_microbatches=self._accumulated_microbatches,
        )

    @endpoint
    async def clear_gradients(self) -> None:
        """Clear accumulated gradients without applying them.

        Use this when you need to discard accumulated gradients without performing
        an optimizer step. Common scenarios:
        - Exception during gradient accumulation
        - Skipping a training step due to some condition
        - Recovering from OOM or other errors

        This is equivalent to calling optimizer.zero_grad() and resetting internal
        accumulation counters.
        """
        self.engine.optimizers.zero_grad()
        self._accumulated_microbatches = 0

    @endpoint
    async def save(
        self,
        name: str | None = None,
        path: str | None = None,
        weights_only: bool = False,
    ) -> str:
        """Save trainer state or weights to persistent storage.

        By default, saves complete training state (model weights, optimizer state,
        learning rate scheduler state, and step counter).

        Args:
            name: Not supported. TitanTrainer uses step-based checkpoint naming.
            path: Not supported. TitanTrainer uses checkpoint.folder from config.
            weights_only: Not supported. TitanTrainer always saves full training state.

        Returns:
            Full path where checkpoint was saved
        """
        if name is not None:
            raise NotImplementedError(
                "TitanTrainer uses step-based checkpoint naming; custom names are not supported"
            )
        if path is not None:
            raise NotImplementedError(
                "TitanTrainer uses the checkpoint.folder from config; custom paths are not supported"
            )
        if weights_only:
            raise NotImplementedError(
                "weights_only is not supported; TitanTrainer always saves full training state"
            )

        self.engine.checkpointer.save(
            curr_step=self.step,
            last_step=False,
        )
        return f"{self.checkpoint.folder}/step-{self.step}"

    @endpoint
    async def load(self, path: str | None = None) -> str:
        """Load a previously saved checkpoint.

        Restores training state from a checkpoint.

        Args:
            path: Not supported. TitanTrainer uses checkpoint.folder from config.

        Returns:
            Path that was loaded
        """
        if path is not None:
            raise NotImplementedError(
                "TitanTrainer uses the checkpoint.folder from config; custom paths are not supported"
            )

        self.engine.checkpointer.load(step=self.step)
        return f"{self.checkpoint.folder}/step-{self.step}"

    @staticmethod
    def _titan_key_to_hf(key: str) -> str:
        """Convert a torchtitan state-dict key to HuggingFace format."""
        import re

        replacements = [
            ("tok_embeddings.", "model.embed_tokens."),
            ("norm.", "model.norm."),
            ("output.", "lm_head."),
        ]
        layer_replacements = [
            ("attention.wq.", "self_attn.q_proj."),
            ("attention.wk.", "self_attn.k_proj."),
            ("attention.wv.", "self_attn.v_proj."),
            ("attention.wo.", "self_attn.o_proj."),
            ("feed_forward.w1.", "mlp.gate_proj."),
            ("feed_forward.w2.", "mlp.down_proj."),
            ("feed_forward.w3.", "mlp.up_proj."),
            ("attention_norm.", "input_layernorm."),
            ("ffn_norm.", "post_attention_layernorm."),
        ]

        for old, new in replacements:
            if key.startswith(old):
                return new + key[len(old):]

        m = re.match(r"layers\.(\d+)\.(.*)", key)
        if m:
            layer_num, rest = m.group(1), m.group(2)
            for old, new in layer_replacements:
                if rest.startswith(old):
                    return f"model.layers.{layer_num}.{new}{rest[len(old):]}"
            return f"model.layers.{layer_num}.{rest}"

        return key

    @endpoint
    async def push_weights(self, policy_version: int) -> None:
        """Push weights to torchstore in HF format."""
        logger.info(f"Pushing weights for policy version {policy_version}")

        start_time = time.perf_counter()
        # Gather full (unsharded) state dict directly from model_parts.
        # This uses PyTorch's get_model_state_dict which handles FSDP/TP properly,
        # avoiding reliance on checkpointer.states which is not available in all
        # torchtitan versions.
        sd = {}
        for model in self.engine.model_parts:
            sd.update(get_model_state_dict(model))
        flattened_state_dict, _ = flatten_state_dict(sd)

        sd_adapter = getattr(self.engine.checkpointer, "sd_adapter", None)
        if sd_adapter is not None:
            hf_state_dict = sd_adapter.to_hf(flattened_state_dict)
        else:
            hf_state_dict = {
                self._titan_key_to_hf(k): v
                for k, v in flattened_state_dict.items()
            }

        for name, param in hf_state_dict.items():
            key = get_param_key(policy_version, name)
            await ts.put(key, param)
        end_time = time.perf_counter()
        logger.info("Completed weights push in %.2f seconds", end_time - start_time)

    @endpoint
    async def cleanup(self) -> None:
        if self.engine.checkpointer:
            self.engine.checkpointer.close()
