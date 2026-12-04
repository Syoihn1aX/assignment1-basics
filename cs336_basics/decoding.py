from __future__ import annotations

from typing import Sequence

import torch


def softmax_with_temperature(
    logits: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """
    对 logits 进行温度缩放并计算数值稳定的 softmax。

    logits:
        (..., vocab_size)

    返回:
        (..., vocab_size)
    """
    if temperature <= 0:
        raise ValueError(
            "temperature must be positive"
        )

    scaled_logits = logits / temperature

    shifted_logits = (
        scaled_logits
        - scaled_logits.max(
            dim=-1,
            keepdim=True,
        ).values
    )

    probabilities = torch.exp(
        shifted_logits
    )

    probabilities = probabilities / probabilities.sum(
        dim=-1,
        keepdim=True,
    )

    return probabilities


def top_p_filter(
    probabilities: torch.Tensor,
    p: float,
) -> torch.Tensor:
    """
    对概率分布执行 nucleus sampling，也叫 top-p sampling。

    输入:
        probabilities: (..., vocab_size)
        p: 保留概率质量，范围为 (0, 1]

    返回:
        过滤并重新归一化后的概率分布
    """
    if not 0 < p <= 1:
        raise ValueError(
            "top_p must satisfy 0 < p <= 1"
        )

    if p == 1.0:
        return probabilities

    sorted_probabilities, sorted_indices = torch.sort(
        probabilities,
        dim=-1,
        descending=True,
    )

    cumulative_probabilities = torch.cumsum(
        sorted_probabilities,
        dim=-1,
    )

    # 先标记累计概率已经超过 p 的位置
    remove_mask = cumulative_probabilities > p

    # 保留第一个使累计概率达到或超过 p 的 token
    remove_mask[..., 1:] = remove_mask[..., :-1].clone()
    remove_mask[..., 0] = False

    filtered_sorted_probabilities = sorted_probabilities.masked_fill(
        remove_mask,
        0.0,
    )

    filtered_probabilities = torch.zeros_like(
        probabilities
    )

    filtered_probabilities.scatter_(
        dim=-1,
        index=sorted_indices,
        src=filtered_sorted_probabilities,
    )

    # 重新归一化，使其成为合法概率分布
    filtered_probabilities = (
        filtered_probabilities
        / filtered_probabilities.sum(
            dim=-1,
            keepdim=True,
        )
    )

    return filtered_probabilities


@torch.no_grad()
def generate(
    model: torch.nn.Module,
    prompt_ids: Sequence[int] | torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_p: float = 1.0,
    eos_id: int | None = None,
) -> list[int]:
    """
    根据 prompt 自回归生成 token。

    返回值包含原始 prompt 和新生成的 token。
    """

    if max_new_tokens < 0:
        raise ValueError(
            "max_new_tokens must be non-negative"
        )

    if temperature <= 0:
        raise ValueError(
            "temperature must be positive"
        )

    if not 0 < top_p <= 1:
        raise ValueError(
            "top_p must satisfy 0 < top_p <= 1"
        )

    if isinstance(prompt_ids, torch.Tensor):
        if prompt_ids.ndim == 1:
            ids = prompt_ids.detach().clone().long()
        elif prompt_ids.ndim == 2:
            if prompt_ids.shape[0] != 1:
                raise ValueError(
                    "prompt_ids batch size must be 1"
                )

            ids = prompt_ids[0].detach().clone().long()
        else:
            raise ValueError(
                "prompt_ids must have shape (T,) or (1, T)"
            )
    else:
        ids = torch.tensor(
            list(prompt_ids),
            dtype=torch.long,
        )

    if ids.numel() == 0:
        raise ValueError(
            "prompt_ids must not be empty"
        )

    try:
        model_device = next(
            model.parameters()
        ).device
    except StopIteration:
        model_device = ids.device

    ids = ids.to(model_device)

    was_training = model.training
    model.eval()

    context_length = getattr(
        model,
        "context_length",
        None,
    )

    for _ in range(max_new_tokens):
        if context_length is None:
            model_input = ids
        else:
            model_input = ids[-context_length:]

        model_input = model_input.unsqueeze(0)

        logits = model(model_input)

        # 只取最后一个位置的 logits
        next_token_logits = logits[:, -1, :]

        if temperature <= 1e-6:
            next_id = torch.argmax(
                next_token_logits,
                dim=-1,
            )
        else:
            probabilities = softmax_with_temperature(
                next_token_logits,
                temperature,
            )

            probabilities = top_p_filter(
                probabilities,
                top_p,
            )

            next_id = torch.multinomial(
                probabilities,
                num_samples=1,
            ).squeeze(-1)

        next_id_value = int(
            next_id.item()
        )

        ids = torch.cat(
            [
                ids,
                next_id.to(ids.device),
            ],
            dim=0,
        )

        if (
            eos_id is not None
            and next_id_value == eos_id
        ):
            break

    if was_training:
        model.train()

    return ids.cpu().tolist()