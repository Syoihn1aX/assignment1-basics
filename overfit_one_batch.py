import torch
import numpy as np

from cs336_basics.data import run_get_batch
from cs336_basics.nn import run_cross_entropy
from cs336_basics.optimizer import AdamW
from cs336_basics.train_model import TrainableTransformerLM


device = (
    "mps"
    if hasattr(torch.backends, "mps")
    and torch.backends.mps.is_available()
    else "cpu"
)

vocab_size = 10000
context_length = 64
d_model = 64
num_layers = 2
num_heads = 4
d_ff = 128
rope_theta = 10000.0

batch_size = 8
num_steps = 500

train_tokens = np.load(
    "train_tokens.npy",
    mmap_mode="r",
)

# 固定随机种子，保证每次取到相同 batch
np.random.seed(42)

x, y = run_get_batch(
    dataset=train_tokens,
    batch_size=batch_size,
    context_length=context_length,
    device=device,
)

model = TrainableTransformerLM(
    vocab_size=vocab_size,
    context_length=context_length,
    d_model=d_model,
    num_layers=num_layers,
    num_heads=num_heads,
    d_ff=d_ff,
    rope_theta=rope_theta,
).to(device)

# 单 batch 实验先关闭 weight decay
optimizer = AdamW(
    model.parameters(),
    lr=1e-3,
    betas=(0.9, 0.999),
    eps=1e-8,
    weight_decay=0.0,
)

model.train()

for step in range(num_steps):
    optimizer.zero_grad()

    logits = model(x)

    loss = run_cross_entropy(
        logits.reshape(-1, vocab_size),
        y.reshape(-1),
    )

    loss.backward()

    optimizer.step()

    if step % 25 == 0 or step == num_steps - 1:
        print(
            f"step={step:04d}, "
            f"loss={loss.item():.6f}"
        )