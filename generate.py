import os

import torch

from cs336_basics.checkpoint import run_load_checkpoint
from cs336_basics.decoding import generate
from cs336_basics.optimizer import AdamW
from cs336_basics.tokenizer import Tokenizer
from cs336_basics.train_model import TrainableTransformerLM


# ============================================================
# 路径配置
# ============================================================

CHECKPOINT_PATH = (
    "experiments/01_ts_40k_16heads/ckpt/best.pt"
)

TOKENIZER_PATH = (
    "out_from_server/tok_10k.pt"
)

OUTPUT_PATH = (
    "experiments/generate/sample.txt"
)


# ============================================================
# 模型配置
# 必须和 checkpoint 完全一致
# ============================================================

VOCAB_SIZE = 10000
CONTEXT_LENGTH = 256
D_MODEL = 512
NUM_LAYERS = 4
NUM_HEADS = 16
D_FF = 1344
ROPE_THETA = 10000.0


def choose_device() -> str:
    if torch.cuda.is_available():
        return "cuda"

    if hasattr(torch.backends, "mps"):
        if torch.backends.mps.is_available():
            return "mps"

    return "cpu"


def main() -> None:
    torch.manual_seed(0)

    device = choose_device()

    print(f"Using device: {device}")
    print(f"Loading tokenizer from: {TOKENIZER_PATH}")
    print(f"Loading checkpoint from: {CHECKPOINT_PATH}")

    if not os.path.exists(TOKENIZER_PATH):
        raise FileNotFoundError(
            f"Tokenizer not found: {TOKENIZER_PATH}"
        )

    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    # 创建输出目录
    os.makedirs(
        os.path.dirname(OUTPUT_PATH),
        exist_ok=True,
    )

    # ========================================================
    # 加载 tokenizer
    # ========================================================

    tokenizer_state = torch.load(
        TOKENIZER_PATH,
        map_location="cpu",
        weights_only=False,
    )

    tokenizer = Tokenizer(
        vocab=tokenizer_state["vocab"],
        merges=tokenizer_state["merges"],
        special_tokens=["<|endoftext|>"],
    )

    # ========================================================
    # 创建模型
    # 配置必须和训练 checkpoint 一致
    # ========================================================

    model = TrainableTransformerLM(
        vocab_size=VOCAB_SIZE,
        context_length=CONTEXT_LENGTH,
        d_model=D_MODEL,
        num_layers=NUM_LAYERS,
        num_heads=NUM_HEADS,
        d_ff=D_FF,
        rope_theta=ROPE_THETA,
    ).to(device)

    # 创建 optimizer 是因为 checkpoint 中包含 optimizer 状态
    optimizer = AdamW(
        model.parameters(),
        lr=3e-4,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
    )

    # ========================================================
    # 加载模型和 optimizer checkpoint
    # ========================================================

    iteration = run_load_checkpoint(
        src=CHECKPOINT_PATH,
        model=model,
        optimizer=optimizer,
    )

    print(f"Loaded checkpoint at iteration: {iteration}")

    model.eval()

    # ========================================================
    # 文本生成
    # ========================================================

    prompt = "Once upon a time"

    prompt_ids = tokenizer.encode(prompt)

    eos_id = tokenizer.special_to_id[
        "<|endoftext|>"
    ]

    output_ids = generate(
        model=model,
        prompt_ids=prompt_ids,
        max_new_tokens=256,
        temperature=0.8,
        top_p=0.9,
        eos_id=eos_id,
    )

    output_text = tokenizer.decode(output_ids)

    print("\nGenerated text:\n")
    print(output_text)

    # ========================================================
    # 保存生成结果
    # ========================================================

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        file.write(output_text)

    print(
        f"\nSaved generated text to: {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()