import numpy as np

tokens = np.random.randint(
    0,
    10000,
    size=100000,
    dtype=np.int64,
)

split = int(len(tokens) * 0.9)

np.save(
    "train_tokens.npy",
    tokens[:split],
)

np.save(
    "valid_tokens.npy",
    tokens[split:])

print("train_tokens.npy and valid_tokens.npy created")