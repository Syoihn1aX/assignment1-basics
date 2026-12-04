import argparse
import logging
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from cs336_basics.checkpoint import (
    run_load_checkpoint,
    run_save_checkpoint,
)
from cs336_basics.data import run_get_batch
from cs336_basics.nn import run_cross_entropy
from cs336_basics.optimizer import (
    AdamW,
    get_lr_cosine_schedule,
    run_gradient_clipping,
)
from cs336_basics.train_model import TrainableTransformerLM


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(device_arg: str | None) -> str:
    if device_arg is not None:
        return device_arg

    if torch.cuda.is_available():
        return "cuda"

    if hasattr(torch.backends, "mps"):
        if torch.backends.mps.is_available():
            return "mps"

    return "cpu"


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("train")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s - %(message)s"
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(
        log_path,
        mode="a",
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger


def round_to_multiple_of_64(value: float) -> int:
    return max(
        64,
        int(round(value / 64) * 64),
    )


def get_default_d_ff(
    d_model: int,
    ffn_type: str,
) -> int:
    if ffn_type == "silu":
        return 4 * d_model

    return round_to_multiple_of_64(
        8 * d_model / 3
    )


def validate_args(args) -> None:
    if args.vocab_size <= 0:
        raise ValueError("vocab_size must be positive")

    if args.context_length <= 0:
        raise ValueError(
            "context_length must be positive"
        )

    if args.d_model <= 0:
        raise ValueError("d_model must be positive")

    if args.num_layers <= 0:
        raise ValueError(
            "num_layers must be positive"
        )

    if args.num_heads <= 0:
        raise ValueError(
            "num_heads must be positive"
        )

    if args.d_model % args.num_heads != 0:
        raise ValueError(
            "d_model must be divisible by num_heads"
        )

    if args.batch_size <= 0:
        raise ValueError(
            "batch_size must be positive"
        )

    if args.num_steps <= 0:
        raise ValueError(
            "num_steps must be positive"
        )

    if args.eval_interval <= 0:
        raise ValueError(
            "eval_interval must be positive"
        )

    if args.eval_iters <= 0:
        raise ValueError(
            "eval_iters must be positive"
        )

    if args.save_interval <= 0:
        raise ValueError(
            "save_interval must be positive"
        )

    if args.warmup_iters < 0:
        raise ValueError(
            "warmup_iters must be non-negative"
        )

    if args.warmup_iters >= args.num_steps:
        raise ValueError(
            "warmup_iters must be smaller than num_steps"
        )

    if args.learning_rate <= 0:
        raise ValueError(
            "learning_rate must be positive"
        )

    if args.min_learning_rate < 0:
        raise ValueError(
            "min_learning_rate must be non-negative"
        )

    if args.max_grad_norm <= 0:
        raise ValueError(
            "max_grad_norm must be positive"
        )


def validate_dataset(
    dataset: np.ndarray,
    name: str,
    vocab_size: int,
    context_length: int,
) -> None:
    if dataset.ndim != 1:
        raise ValueError(
            f"{name} must be a 1D array"
        )

    if not np.issubdtype(
        dataset.dtype,
        np.integer,
    ):
        raise ValueError(
            f"{name} must contain integer token IDs"
        )

    if len(dataset) <= context_length:
        raise ValueError(
            f"{name} must be longer than "
            f"context_length"
        )

    if dataset.size == 0:
        raise ValueError(
            f"{name} is empty"
        )

    min_token = int(dataset.min())
    max_token = int(dataset.max())

    if min_token < 0:
        raise ValueError(
            f"{name} contains negative token IDs"
        )

    if max_token >= vocab_size:
        raise ValueError(
            f"{name} contains token ID {max_token}, "
            f"but vocab_size is {vocab_size}"
        )


def compute_gradient_norm(
    model: torch.nn.Module,
) -> float:
    squared_norm = 0.0

    for parameter in model.parameters():
        if parameter.grad is None:
            continue

        squared_norm += (
            parameter.grad.detach()
            .float()
            .pow(2)
            .sum()
            .item()
        )

    return math.sqrt(squared_norm)


@torch.no_grad()
def estimate_loss(
    model: torch.nn.Module,
    dataset: np.ndarray,
    batch_size: int,
    context_length: int,
    vocab_size: int,
    device: str,
    eval_iters: int,
) -> float:
    model.eval()

    losses = []

    for _ in range(eval_iters):
        x, y = run_get_batch(
            dataset=dataset,
            batch_size=batch_size,
            context_length=context_length,
            device=device,
        )

        logits = model(x)

        loss = run_cross_entropy(
            logits.reshape(-1, vocab_size),
            y.reshape(-1),
        )

        losses.append(loss.item())

    model.train()

    return sum(losses) / len(losses)


def build_model(
    args,
    d_ff: int,
    device: str,
) -> torch.nn.Module:
    model = TrainableTransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=d_ff,
        rope_theta=args.rope_theta,
        norm_type=args.norm_type,
        norm_placement=args.norm_placement,
        pos_emb=args.pos_emb,
        ffn_type=args.ffn_type,
    )

    return model.to(device)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train-data",
        type=str,
        default="data/train_tokens.npy",
    )

    parser.add_argument(
        "--valid-data",
        type=str,
        default="data/valid_tokens.npy",
    )

    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints",
    )

    parser.add_argument(
        "--log-file",
        type=str,
        default="train.log",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--device",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--vocab-size",
        type=int,
        default=10000,
    )

    parser.add_argument(
        "--context-length",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--d-model",
        type=int,
        default=512,
    )

    parser.add_argument(
        "--num-layers",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--num-heads",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--d-ff",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--rope-theta",
        type=float,
        default=10000.0,
    )

    parser.add_argument(
        "--norm-type",
        choices=["rmsnorm", "none"],
        default="rmsnorm",
    )

    parser.add_argument(
        "--norm-placement",
        choices=["pre", "post"],
        default="pre",
    )

    parser.add_argument(
        "--pos-emb",
        choices=["rope", "nope"],
        default="rope",
    )

    parser.add_argument(
        "--ffn-type",
        choices=["swiglu", "silu"],
        default="swiglu",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--num-steps",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--eval-interval",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--eval-iters",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--save-interval",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=3e-4,
    )

    parser.add_argument(
        "--min-learning-rate",
        type=float,
        default=3e-5,
    )

    parser.add_argument(
        "--warmup-iters",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=1.0,
    )

    args = parser.parse_args()

    validate_args(args)
    set_seed(args.seed)

    device = choose_device(args.device)

    if args.d_ff is None:
        d_ff = get_default_d_ff(
            d_model=args.d_model,
            ffn_type=args.ffn_type,
        )
    else:
        d_ff = args.d_ff

    checkpoint_dir = Path(
        args.checkpoint_dir
    )
    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    logger = setup_logger(
        Path(args.log_file)
    )

    logger.info(
        f"Using device: {device}"
    )

    logger.info(
        f"Random seed: {args.seed}"
    )

    logger.info(
        f"norm_type={args.norm_type}, "
        f"norm_placement={args.norm_placement}, "
        f"pos_emb={args.pos_emb}, "
        f"ffn_type={args.ffn_type}, "
        f"d_ff={d_ff}"
    )

    train_tokens = np.load(
        args.train_data,
        mmap_mode="r",
    )

    valid_tokens = np.load(
        args.valid_data,
        mmap_mode="r",
    )

    validate_dataset(
        dataset=train_tokens,
        name="train_tokens",
        vocab_size=args.vocab_size,
        context_length=args.context_length,
    )

    validate_dataset(
        dataset=valid_tokens,
        name="valid_tokens",
        vocab_size=args.vocab_size,
        context_length=args.context_length,
    )

    logger.info(
        f"Training tokens: {len(train_tokens)}"
    )

    logger.info(
        f"Validation tokens: {len(valid_tokens)}"
    )

    model = build_model(
        args=args,
        d_ff=d_ff,
        device=device,
    )

    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=args.weight_decay,
    )

    latest_path = checkpoint_dir / "latest.pt"
    best_path = checkpoint_dir / "best.pt"

    start_iteration = 0
    best_valid_loss = float("inf")

    if args.resume:
        if not latest_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {latest_path}"
            )

        start_iteration = run_load_checkpoint(
            src=latest_path,
            model=model,
            optimizer=optimizer,
        )

        logger.info(
            f"Resumed from iteration "
            f"{start_iteration}"
        )

    model.train()

    for iteration in range(
        start_iteration,
        args.num_steps,
    ):
        start_time = time.time()

        learning_rate = get_lr_cosine_schedule(
            it=iteration,
            max_learning_rate=args.learning_rate,
            min_learning_rate=args.min_learning_rate,
            warmup_iters=args.warmup_iters,
            cosine_cycle_iters=args.num_steps,
        )

        for group in optimizer.param_groups:
            group["lr"] = learning_rate

        x, y = run_get_batch(
            dataset=train_tokens,
            batch_size=args.batch_size,
            context_length=args.context_length,
            device=device,
        )

        optimizer.zero_grad()

        logits = model(x)

        loss = run_cross_entropy(
            logits.reshape(-1, args.vocab_size),
            y.reshape(-1),
        )

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite loss at step "
                f"{iteration}: {loss.item()}"
            )

        loss.backward()

        # 先记录裁剪前的梯度范数
        raw_grad_norm = compute_gradient_norm(model)

        run_gradient_clipping(
            model.parameters(),
            max_l2_norm=args.max_grad_norm,
        )

        # 再记录裁剪后的梯度范数
        clipped_grad_norm = compute_gradient_norm(model)

        optimizer.step()

        elapsed = time.time() - start_time

        processed_tokens = (
            (iteration + 1)
            * args.batch_size
            * args.context_length
        )

        if (
            iteration + 1
        ) % args.eval_interval == 0:
            valid_loss = estimate_loss(
                model=model,
                dataset=valid_tokens,
                batch_size=args.batch_size,
                context_length=args.context_length,
                vocab_size=args.vocab_size,
                device=device,
                eval_iters=args.eval_iters,
            )

            perplexity = math.exp(valid_loss)

            logger.info(
                f"step={iteration + 1:06d} "
                f"train_loss={loss.item():.6f} "
                f"valid_loss={valid_loss:.6f} "
                f"perplexity={perplexity:.4f} "
                f"lr={learning_rate:.6e} "
                f"raw_grad_norm={raw_grad_norm:.6f} "
                f"clipped_grad_norm={clipped_grad_norm:.6f} "
                f"tokens={processed_tokens} "
                f"time={elapsed:.3f}s"
            )

            if valid_loss < best_valid_loss:
                best_valid_loss = valid_loss

                run_save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    iteration=iteration + 1,
                    out=best_path,
                )

                logger.info(
                    f"Saved best checkpoint: "
                    f"{best_path}"
                )
        else:
            logger.info(
                f"step={iteration + 1:06d} "
                f"train_loss={loss.item():.6f} "
                f"lr={learning_rate:.6e} "
                f"raw_grad_norm={raw_grad_norm:.6f} "
                f"clipped_grad_norm={clipped_grad_norm:.6f} "
                f"tokens={processed_tokens} "
                f"time={elapsed:.3f}s"
            )

        if (
            iteration + 1
        ) % args.save_interval == 0:
            step_path = (
                checkpoint_dir
                / f"step_{iteration + 1}.pt"
            )

            run_save_checkpoint(
                model=model,
                optimizer=optimizer,
                iteration=iteration + 1,
                out=step_path,
            )

            run_save_checkpoint(
                model=model,
                optimizer=optimizer,
                iteration=iteration + 1,
                out=latest_path,
            )

            logger.info(
                f"Saved checkpoint: {step_path}"
            )

    run_save_checkpoint(
        model=model,
        optimizer=optimizer,
        iteration=args.num_steps,
        out=latest_path,
    )

    logger.info("Training complete")

    logger.info(
        f"Latest checkpoint: {latest_path}"
    )

    if best_path.exists():
        logger.info(
            f"Best checkpoint: {best_path}"
        )


if __name__ == "__main__":
    main()