# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass
from pathlib import Path

from datasets import load_dataset
from forge.controller.actor import ForgeActor
from forge.observability.metrics import record_metric, Reduce
from monarch.actor import endpoint
from vllm.transformers_utils.tokenizer import get_tokenizer

# Default prompts dir (NeMo-RL-style prompt templates)
_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


def _load_prompt_file(path: str | None) -> str | None:
    """Load prompt template from file. Tries path as-is, then relative to apps/grpo/prompts."""
    if path is None:
        return None
    p = Path(path)
    if not p.is_absolute():
        if not p.exists():
            alt = _PROMPTS_DIR / p.name
            if alt.exists():
                p = alt
            else:
                p = _PROMPTS_DIR / path
    if not p.exists():
        raise FileNotFoundError(f"Prompt file not found: {path} (tried {p})")
    return p.read_text(encoding="utf-8").strip()


@dataclass
class DatasetActor(ForgeActor):
    """Actor wrapper for HuggingFace dataset to provide async interface.

    Optional prompt_file / system_prompt_file align with NeMo-RL (e.g. examples/prompts/cot.txt).
    If set, the prompt template is loaded and the question is formatted with template.format(question);
    chat template is applied with optional system message then user message (add_generation_prompt=True).
    If not set, uses the legacy GSM8K transform (system + user with <think>/<answer> instructions).
    """

    path: str = "openai/gsm8k"
    revision: str = "main"
    data_split: str = "train"
    streaming: bool = True
    model: str = ""
    seed: int = 42
    prompt_file: str | None = None
    system_prompt_file: str | None = None

    @endpoint
    async def setup(self):
        self._tokenizer = get_tokenizer(self.model)
        self._epoch = 0

        prompt_template = _load_prompt_file(self.prompt_file)
        system_prompt = _load_prompt_file(self.system_prompt_file)

        if prompt_template is not None:
            # NeMo-RL style: user message = prompt.format(question), optional system, no <think> tags
            def transform(sample):
                question: str = sample["question"]
                user_content = prompt_template.format(question)
                as_chat = []
                if system_prompt:
                    as_chat.append({"role": "system", "content": system_prompt})
                as_chat.append({"role": "user", "content": user_content})
                formatted_request = self._tokenizer.apply_chat_template(
                    as_chat,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                target: str = sample["answer"]
                formatted_target = target.split("#### ")[1] if "#### " in target else target
                return {"request": formatted_request, "target": formatted_target}
        else:
            # Legacy GSM8K transform (<think> and <answer> instructions)
            def transform(sample):
                system_prompt_legacy = (
                    "A conversation between User and Assistant. The user asks a question, "
                    "and the Assistant solves it. The assistant first thinks about the reasoning "
                    "process and then provides the user with the answer. The reasoning "
                    "process and answer are enclosed within <think></think> and <answer></answer> "
                    "tags, respectively, i.e., <think>reasoning process here</think> "
                    "<answer>answer here</answer>."
                )
                request: str = sample["question"]
                as_chat = [
                    {"role": "system", "content": system_prompt_legacy},
                    {"role": "user", "content": request},
                ]
                formatted_request = self._tokenizer.apply_chat_template(
                    as_chat,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                target: str = sample["answer"]
                formatted_target = target.split("#### ")[1]
                return {"request": formatted_request, "target": formatted_target}

        self._base_dataset = load_dataset(
            self.path, self.revision, split=self.data_split, streaming=self.streaming
        )
        self._base_dataset = self._base_dataset.map(transform)
        self._base_dataset = self._base_dataset.shuffle(seed=self.seed)
        self._base_dataset.set_epoch(self._epoch)
        self._iterator = iter(self._base_dataset)

    @endpoint
    async def sample(self) -> dict[str, str] | None:
        try:
            sample = next(self._iterator)

            record_metric("dataset/sample/current_epoch", self._epoch, Reduce.MAX)

            return sample
        except StopIteration:
            # Restart iterator for next epoch with reshuffling
            self._epoch += 1
            print(
                f"Dataset epoch {self._epoch - 1} completed. Starting epoch {self._epoch}"
            )
            self._base_dataset.set_epoch(self._epoch)
            self._iterator = iter(self._base_dataset)
            return next(self._iterator)

    @endpoint
    async def pad_token(self):
        # Use pad_token_id if available, otherwise use eos_token_id
        # Llama models don't have a pad token by default
        if self._tokenizer.pad_token_id is not None:
            return self._tokenizer.pad_token_id
        else:
            return self._tokenizer.eos_token_id
