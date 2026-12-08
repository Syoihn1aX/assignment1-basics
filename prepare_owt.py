import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from cs336_basics.tokenizer import Tokenizer, train_bpe


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
TRAIN_TEXT = Path(os.environ.get("TRAIN_TEXT", DATA_DIR / "owt_train.txt"))
VALID_TEXT = Path(os.environ.get("VALID_TEXT", DATA_DIR / "owt_valid.txt"))
TOKENIZER_PATH = Path(os.environ.get("TOKENIZER_PATH", ROOT / "out" / "tok_owt_32k.pt"))

VOCAB_SIZE = 32_000
SPECIAL_TOKENS = ["<|endoftext|>"]
TOKEN_DTYPE = np.dtype(np.uint16)
CHUNK_TOKENS = 1_000_000


def load_or_train_tokenizer() -> Tokenizer:
    if TOKENIZER_PATH.is_file():
        print(f"加载 tokenizer：{TOKENIZER_PATH}", flush=True)
        state = torch.load(TOKENIZER_PATH, map_location="cpu", weights_only=False)
        vocab, merges = state["vocab"], state["merges"]
    else:
        print(f"在训练集上训练 {VOCAB_SIZE} 词表的 BPE", flush=True)
        vocab, merges = train_bpe(
            TRAIN_TEXT,
            VOCAB_SIZE,
            SPECIAL_TOKENS,
        )

    if len(vocab) != VOCAB_SIZE or set(vocab) != set(range(VOCAB_SIZE)):
        raise ValueError(f"词表必须包含连续的 {VOCAB_SIZE} 个 token ID")

    for special_token in SPECIAL_TOKENS:
        if special_token.encode("utf-8") not in vocab.values():
            raise ValueError(f"词表缺少特殊 token {special_token!r}")

    tokenizer = Tokenizer(vocab, merges, special_tokens=SPECIAL_TOKENS)

    if not TOKENIZER_PATH.exists():
        TOKENIZER_PATH.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=TOKENIZER_PATH.parent) as temp_dir:
            temp_path = Path(temp_dir) / TOKENIZER_PATH.name
            torch.save({"vocab": vocab, "merges": merges}, temp_path)
            os.replace(temp_path, TOKENIZER_PATH)
        print(f"已保存 tokenizer：{TOKENIZER_PATH}", flush=True)

    return tokenizer


def encode_file(
    tokenizer: Tokenizer,
    source: Path,
    destination: Path,
) -> None:
    byte_count = 0
    token_count = 0

    def count_bytes(lines):
        nonlocal byte_count
        for line in lines:
            byte_count += len(line.encode("utf-8"))
            yield line

    print(f"正在编码：{source.name}", flush=True)

    with TemporaryDirectory(dir=destination.parent) as temp_dir:
        raw_path = Path(temp_dir) / "tokens.bin"
        npy_path = Path(temp_dir) / destination.name

        buffer = np.empty(CHUNK_TOKENS, dtype=TOKEN_DTYPE)
        buffered = 0

        with (
            source.open("r", encoding="utf-8") as text_file,
            raw_path.open("wb") as raw_file,
        ):
            for token_id in tokenizer.encode_iterable(count_bytes(text_file)):
                if not 0 <= token_id < VOCAB_SIZE:
                    raise ValueError(f"{source.name} 产生了非法 token ID {token_id}")

                buffer[buffered] = token_id
                buffered += 1

                if buffered == CHUNK_TOKENS:
                    buffer.tofile(raw_file)
                    token_count += buffered
                    buffered = 0

            buffer[:buffered].tofile(raw_file)
            token_count += buffered

        if token_count == 0:
            raise ValueError(f"{source.name} 编码后没有 token")

        raw_tokens = np.memmap(raw_path, mode="r", dtype=TOKEN_DTYPE)
        npy_tokens = np.lib.format.open_memmap(
            npy_path,
            mode="w+",
            dtype=TOKEN_DTYPE,
            shape=(token_count,),
        )

        for start in range(0, token_count, CHUNK_TOKENS):
            stop = min(start + CHUNK_TOKENS, token_count)
            npy_tokens[start:stop] = raw_tokens[start:stop]

        npy_tokens.flush()
        del npy_tokens, raw_tokens
        os.replace(npy_path, destination)

    print(
        f"{destination.name} | "
        f"Token 数 {token_count:,} | "
        f"字节数 {byte_count:,} | "
        f"压缩率 {byte_count / token_count:.3f} bytes/token",
        flush=True,
    )


def main() -> None:
    for source in (TRAIN_TEXT, VALID_TEXT):
        if not source.is_file():
            raise FileNotFoundError(f"找不到语料文件：{source}")

    tokenizer = load_or_train_tokenizer()
    encode_file(tokenizer, TRAIN_TEXT, DATA_DIR / "owt_train_tokens.npy")
    encode_file(tokenizer, VALID_TEXT, DATA_DIR / "owt_valid_tokens.npy")


if __name__ == "__main__":
    main()
