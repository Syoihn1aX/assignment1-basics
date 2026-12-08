from __future__ import annotations

import regex
import os
from collections.abc import Iterable, Iterator
from typing import Any

from collections import Counter, defaultdict
import os
from typing import BinaryIO


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)
        while True:
            mini_chunk = file.read(mini_chunk_size)
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    return sorted(set(chunk_boundaries))

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

class Tokenizer:
    def __init__(self, vocab, merges, special_tokens=None):
        self.vocab = dict(vocab)
        self.token_to_id = {b: i for i, b in self.vocab.items()}

        self.merge_ranks = {pair: rank for rank, pair in enumerate(merges)}
        self.merged = {pair: pair[0] + pair[1] for pair in self.merge_ranks}

        self.special_tokens = [t for t in (special_tokens or []) if t]
        self.special_to_id = {}
        next_id = max(self.vocab)+1 if self.vocab else 0
        for token in sorted(self.special_tokens, key=len, reverse=True):
            data = token.encode("utf-8")
            if data in self.token_to_id:
                tid = self.token_to_id[data]
            else:
                while next_id in self.vocab:
                    next_id += 1

                tid = next_id
                self.vocab[tid] = data
                self.token_to_id[data] = tid
                next_id += 1
            self.special_to_id[token] = tid

        if self.special_to_id:
            alts = "|".join(
                regex.escape(t) for t in sorted(self.special_to_id, key=len, reverse=True) 
            )
            self._special_re = regex.compile(f"({alts})")
            self._max_special_len = max(len(t) for t in self.special_to_id)
        else:
            self._special_re =None
            self._max_special_len = 0

        self._cache = {}

    def encode(self, text):
        if not text:
            return []
        if self._special_re is None:
            return self._encode_ordinary(text)

        ids = []
        for piece in self._special_re.split(text):
            if not piece:
                continue
            sid = self.special_to_id.get(piece)
            if sid is not None:
                ids.append(sid)
            else:
                ids.extend(self._encode_ordinary(piece))
        return ids

    def _encode_ordinary(self, text):
        ids = []
        for m in regex.finditer(PAT, text):
            ids.extend(self._encode_pretoken(m.group()))
        return ids

    def _encode_pretoken(self, piece):
        tokens = self._bpe(piece.encode("utf-8"))
        return [self.token_to_id[t] for t in tokens]

    def _bpe(self, data):
        cached = self._cache.get(data)
        if cached is not None:
            return cached

        symbols = [bytes([b]) for b in data]
        while len(symbols) > 1:
            best_rank = None
            best_pair = None
            for left, right in zip(symbols, symbols[1:]):
                rank = self.merge_ranks.get((left, right))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank, best_pair = rank, (left, right)
            if best_pair is None:
                break
            symbols = self._merge_all(symbols, best_pair)

        if len(self._cache) > 8192:
            self._cache.clear()
        self._cache[data] = symbols
        return symbols

    def _merge_all(self, symbols, pair):
        left, right = pair
        merged = self.merged[pair]
        out = []
        i = 0
        while i < len(symbols):
            if i + 1 < len(symbols) and symbols[i] == left and symbols[i + 1] == right:
                out.append(merged)
                i += 2
            else:
                out.append(symbols[i])
                i += 1
        return out

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")
    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        buffer = ""
        for chunk in iterable:
            buffer += chunk
            cut = self._safe_cut(buffer)
            if cut:
                yield from self.encode(buffer[:cut])
                buffer = buffer[cut:]
        if buffer:
            yield from self.encode(buffer)

    def _safe_cut(self, buffer):
        n = len(buffer)
        if self._special_re is None:
            cut = n
        else:
            cut = n -self._max_special_len
            if cut <= 0:
                return 0
            for m in self._special_re.finditer(buffer):
                if m.start() < cut < m.end():
                    cut = m.end()

        base = 0
        if self._special_re is not None:
            for m in self._special_re.finditer(buffer, 0, cut):
                base = m.end()
        seg = buffer[base:cut]
        if not seg:
            return cut
        last_start = 0
        for m in regex.finditer(PAT, seg):
            last_start = m.start()
        cut = base + last_start

        while cut > 0 and regex.fullmatch(r"\s", buffer[cut - 1]):
            cut -= 1
        return cut

def split_special_tokens(text, special_tokens):
    if not special_tokens:
        return [text]

    pattern = regex.compile(
        "(" + "|".join(
            regex.escape(token)
            for token in sorted(
                special_tokens, key=len, reverse=True
            )
        ) + ")"
    )

    return [part for part in pattern.split(text) if part]

def merge_pair(word, pair):
    merged = []
    i = 0

    while i < len(word):
        if(
            i + 1 < len(word) and word[i] == pair[0] and word[i + 1] == pair[1]
        ):
            merged.append(pair[0] + pair[1])
            i += 2
        else:
            merged.append(word[i])
            i += 1

    return tuple(merged)

def train_bpe(input_path, vocab_size, special_tokens):
    special_tokens = list(
        dict.fromkeys(
            token
            for token in (special_tokens or [])
            if token
        )
    )

    if vocab_size < 256 + len(special_tokens):
        raise ValueError(
            "vocab_size is too small"
        )

    pretoken_counts = Counter()

    with open(input_path, "rb") as file:
        split_token = special_tokens[0].encode("utf-8") if special_tokens else b"\n"
        boundaries = find_chunk_boundaries(file, 64, split_token)
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            file.seek(start)
            chunk = file.read(end - start).decode("utf-8")
            for segment in split_special_tokens(chunk, special_tokens):
                if segment in special_tokens:
                    continue
                for match in regex.finditer(PAT, segment):
                    pretoken_counts[match.group()] += 1

    # 将每个 pre-token 转换成字节符号序列
    word_counts = {}

    for pretoken, frequency in pretoken_counts.items():
        byte_word = tuple(
            bytes([byte])
            for byte in pretoken.encode("utf-8")
        )

        word_counts[byte_word] = (
            word_counts.get(byte_word, 0)
            + frequency
        )

    # 每个 unique word 分配一个编号
    words = []
    freqs = []

    for word, frequency in word_counts.items():
        words.append(word)
        freqs.append(frequency)

    # pair 的全局加权频次
    pair_counts = Counter()

    # pair 到 word 编号的倒排索引
    pair_to_words = defaultdict(set)

    def word_pairs(word):
        """
        返回当前 word 中所有相邻 pair 的出现次数。
        """
        return Counter(
            (
                word[index],
                word[index + 1],
            )
            for index in range(len(word) - 1)
        )

    # 初始化 pair 统计和倒排索引
    for word_index, word in enumerate(words):
        local_pairs = word_pairs(word)

        for pair, count in local_pairs.items():
            pair_counts[pair] += (
                count * freqs[word_index]
            )
            pair_to_words[pair].add(word_index)

    # 初始 byte vocabulary
    vocab = {
        index: bytes([index])
        for index in range(256)
    }

    merges = []

    num_merges = (
        vocab_size
        - 256
        - len(special_tokens)
    )

    for _ in range(num_merges):
        if not pair_counts:
            break

        # 保持参考实现的平局规则
        best_pair = max(
            pair_counts,
            key=lambda pair: (
                pair_counts[pair],
                pair,
            ),
        )

        if pair_counts[best_pair] <= 0:
            break

        merges.append(best_pair)

        # 创建新的合并 token
        new_token = (
            best_pair[0]
            + best_pair[1]
        )

        vocab[len(vocab)] = new_token

        # 只有包含 best_pair 的 word 会受到影响
        affected_words = pair_to_words.pop(
            best_pair,
            set(),
        )

        for word_index in affected_words:
            old_word = words[word_index]
            frequency = freqs[word_index]

            # 删除旧 word 中所有 pair 的贡献
            old_pairs = word_pairs(old_word)

            for pair, count in old_pairs.items():
                pair_counts[pair] -= (
                    count * frequency
                )

                pair_to_words[pair].discard(
                    word_index
                )

                # 删除频次为 0 的旧 pair
                if pair_counts[pair] <= 0:
                    del pair_counts[pair]

                # 删除不再属于任何 word 的倒排索引
                if not pair_to_words[pair]:
                    pair_to_words.pop(
                        pair,
                        None,
                    )

            # 执行当前 merge
            new_word = merge_pair(
                old_word,
                best_pair,
            )

            words[word_index] = new_word

            # 添加新 word 中所有 pair 的贡献
            new_pairs = word_pairs(new_word)

            for pair, count in new_pairs.items():
                pair_counts[pair] += (
                    count * frequency
                )
                pair_to_words[pair].add(
                    word_index
                )

    # 特殊 token 放在 vocabulary 的最后
    for token in special_tokens:
        vocab[len(vocab)] = token.encode(
            "utf-8"
        )

    return vocab, merges
def get_tokenizer(vocab, merges, special_tokens=None) -> Any:
    return Tokenizer(vocab, merges, special_tokens)