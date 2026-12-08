"""Generate text with the OpenWebText model (32K vocab)."""

import argparse
import os

import torch

from cs336_basics.checkpoint import run_load_checkpoint
from cs336_basics.decoding import generate
from cs336_basics.optimizer import AdamW
from cs336_basics.tokenizer import Tokenizer
from cs336_basics.train_model import TrainableTransformerLM


# 与 out/ckpt_owt 训练时使用的配置保持一致
VOCAB_SIZE = 32_000
CONTEXT_LENGTH = 256
D_MODEL = 512
NUM_LAYERS = 4
NUM_HEADS = 16
D_FF = 1344
ROPE_THETA = 10000.0


def choose_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="out/ckpt_owt/best.pt")
    parser.add_argument("--tokenizer", default="out/tok_owt_32k.pt")
    parser.add_argument("--output", default="experiments/generate_owt/sample.txt")
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = choose_device()

    print(f"Using device: {device}")
    print(f"Loading tokenizer from: {args.tokenizer}")
    print(f"Loading checkpoint from: {args.checkpoint}")

    if not os.path.exists(args.tokenizer):
        raise FileNotFoundError(f"Tokenizer not found: {args.tokenizer}")
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    state = torch.load(args.tokenizer, map_location="cpu", weights_only=False)
    tokenizer = Tokenizer(
        vocab=state["vocab"],
        merges=state["merges"],
        special_tokens=["<|endoftext|>"],
    )

    model = TrainableTransformerLM(
        vocab_size=VOCAB_SIZE,
        context_length=CONTEXT_LENGTH,
        d_model=D_MODEL,
        num_layers=NUM_LAYERS,
        num_heads=NUM_HEADS,
        d_ff=D_FF,
        rope_theta=ROPE_THETA,
    ).to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
    )

    iteration = run_load_checkpoint(
        src=args.checkpoint,
        model=model,
        optimizer=optimizer,
    )
    print(f"Loaded checkpoint at iteration: {iteration}")
    model.eval()

    prompt_ids = tokenizer.encode(args.prompt)
    eos_id = tokenizer.special_to_id["<|endoftext|>"]

    output_ids = generate(
        model=model,
        prompt_ids=prompt_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        eos_id=eos_id,
    )

    text = tokenizer.decode(output_ids)
    print("\nGenerated text:\n")
    print(text)

    with open(args.output, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"\nSaved generated text to: {args.output}")


if __name__ == "__main__":
    main()
