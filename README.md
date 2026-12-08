# CS336 Assignment 1：从零实现 Transformer 语言模型

个人仓库：<https://github.com/Syoihn1aX/assignment1-basics>

本项目基于 Stanford CS336 Assignment 1 框架，从零实现了字节级 BPE 分词器、Transformer
语言模型、优化器与训练基础设施，并在 TinyStories 上完成了训练、消融与超参数实验。
官方作业文档见 [`cs336_assignment1_basics.pdf`](./cs336_assignment1_basics.pdf)。

## 仓库信息

- 开发分支：`lab5-work`
- 最新提交：以 `git log --oneline -1` 为准

## 新增与修改的文件

| 文件 | 类型 | 主要内容 |
|---|---|---|
| `cs336_basics/tokenizer.py` | 新增 | 字节级 BPE 训练（`train_bpe`，支持分块读取大语料）、特殊 token 切分、`Tokenizer` 的 `encode` / `decode` / `encode_iterable` |
| `cs336_basics/nn.py` | 新增 | Linear、Embedding、SiLU、RMSNorm、SwiGLU、scaled dot-product attention、RoPE、softmax、cross-entropy |
| `cs336_basics/model.py` | 新增 | 多头自注意力（含/不含 RoPE）、Transformer Block、Transformer LM 前向 |
| `cs336_basics/train_model.py` | 新增 | `nn.Module` 封装：`RMSNorm`、`MultiHeadSelfAttention`、`SwiGLU`、`SiLUFFN`、`TransformerBlock`、`TrainableTransformerLM`，并支持消融开关（norm / 位置编码 / FFN 类型） |
| `cs336_basics/optimizer.py` | 新增 | `AdamW`、`get_lr_cosine_schedule`、`run_gradient_clipping` |
| `cs336_basics/data.py` | 新增 | `run_get_batch`（随机起点、x/y 错位、device 处理） |
| `cs336_basics/checkpoint.py` | 新增 | `run_save_checkpoint` / `run_load_checkpoint` |
| `cs336_basics/decoding.py` | 新增 | 温度缩放 softmax、top-p 过滤、自回归 `generate` |
| `cs336_basics/pretokenization_example.py` | 保持原样 | 课程提供的分块示例（其 `find_chunk_boundaries` 已复制进 `tokenizer.py`，避免 import 时执行示例代码） |
| `train.py` | 新增 | 训练循环：命令行配置、memmap 数据、AdamW + cosine + 梯度裁剪、定期验证、checkpoint、日志、消融开关 |
| `prepare_tinystories.py` | 新增 | 训练 TinyStories tokenizer 并编码为 uint16 npy |
| `prepare_owt.py` | 新增 | 同上，用于 OpenWebText（32K 词表） |
| `generate.py` | 新增 | 加载 checkpoint 并按温度 / top-p 生成文本 |
| `make_smoke_data.py` / `overfit_one_batch.py` | 新增 | 冒烟测试与单 batch 过拟合调试 |
| `tests/adapters.py` | 修改 | 把官方测试接到个人实现（测试文件本身未改动） |
| `pyproject.toml`、`uv.lock` | 修改 | 固定 `torch==2.6.0`（服务器驱动为 CUDA 12.4） |
| `.gitignore` | 修改 | 忽略 `data/`、`out/`、`*.npy`、checkpoint |
| `README.md` / `REPORT.md` / `ANSWERS.md` / `experiments.md` | 新增/修改 | 说明、实验报告、书面题回答、实验记录 |

## 已实现功能

- 字节级 BPE：GPT-2 风格预分词、加权 pair 统计、确定性平局、特殊 token 硬边界、
  流式 `encode_iterable`、与 tiktoken 的 GPT-2 编码逐 id 一致；
- Transformer：RMSNorm、SwiGLU、causal SDPA、RoPE、多头注意力、pre-norm Block、LM；
- 训练：AdamW、warmup + cosine、全局 L2 梯度裁剪、memmap 数据、checkpoint、验证与日志；
- 推理：温度缩放与 top-p 采样，生成到 `<|endoftext|>` 或达到最大长度；
- 实验开关：`--norm-type`、`--norm-placement`、`--pos-emb`、`--ffn-type`。

## 验证

官方测试套件（macOS：46 passed, 2 skipped；Linux：47 passed, 1 xfailed）全部通过：

```bash
uv run pytest -q tests/
```

其中 2 个 skip 是依赖 Linux `RLIMIT_AS` 的内存测试；1 个 xfail 是课程标记的预期失败。

## 实验设置与结果（TinyStories）

数据：10K BPE，541,231,656 训练 token / 5,465,905 验证 token，编码为 uint16。
模型：d_model 512、4 层、16 头、d_ff 1344、ctx 256、vocab 10000，约 22.7M 参数。
优化：AdamW，lr 1e-3 → 1e-4，warmup 1000，wd 0.01，裁剪 1.0；40k 步、batch 32（327.68M token）。
硬件：单张 RTX 4090，约 41 分钟。

| 实验 | 变更 | 最终 valid | 最终 ppl |
|---|---|---|---|
| 基线 | — | **1.322** | **3.75** |
| 去掉 RMSNorm（lr 1e-3） | `--norm-type none` | 发散（step≈3000） | — |
| 去掉 RMSNorm（lr 1e-4） | 同上 + lr 1e-4 | 1.678 | 5.36 |
| post-norm | `--norm-placement post` | 1.331 | 3.78 |
| NoPE | `--pos-emb nope` | 1.386 | 4.00 |
| SiLU FFN | `--ffn-type silu --d-ff 2048` | 1.328 | 3.77 |

学习率扫描（40k 步）：1e-4 → 1.446，3e-4 → 1.369，**1e-3 → 1.322**，3e-3 → 1.958，
1e-2 → 2.447，3e-2 → 2.971（后两者在裁剪 1.0 下未 NaN，但已不收敛）。

batch 扫描（固定 2000 万 token）：batch 1 → 2.495，8 → 1.833，32 → 1.760，64 → 1.844；
吞吐从 ~1k token/s（batch 1）提升到 ~135k token/s（batch 64）。

### OpenWebText

32K BPE、27.27 亿训练 token，同架构同步数（40k）训练：

| 指标 | TinyStories | OpenWebText |
|---|---|---|
| 最终 valid | 1.322 | 3.8395 |
| 最终 ppl | 3.75 | 46.50 |
| 40k 步覆盖比例 | ~60% | ~12% |

OWT 模型的生成文本语法基本正确，但语义发散、重复明显；原因（数据熵更高、词表更大、
覆盖不足）见 `REPORT.md`。

完整曲线见 `figures/`（fig01~fig11），逐条记录见 `experiments.md`，整理后的报告见 `REPORT.md`。

基线模型（`01_ts_40k_16heads`，valid 1.307 @ 38k）生成样例（temperature 0.8，top-p 0.9）：

> Once upon a time, there was a little girl named Lily. She had a big, red ball. ...
> Then, a bird came down from the sky. The bird had the ball in its beak. ...
> They played together every day. `<|endoftext|>`

## 环境配置

要求 Python 3.12 / 3.13，使用 `uv`：

```bash
uv sync
# 国内可加镜像
UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple uv sync
```

`pyproject.toml` 固定 `torch==2.6.0`：服务器驱动为 CUDA 12.4，PyPI 上 torch 2.6.0 的 Linux
wheel 正是 CUDA 12.4 构建。

## 运行方式

```bash
# 单元测试
uv run pytest -q tests/

# 训练 tokenizer 并编码数据
uv run python prepare_tinystories.py
uv run python prepare_owt.py

# 训练语言模型
uv run python train.py \
  --train-data data/train_tokens.npy \
  --valid-data data/valid_tokens.npy \
  --vocab-size 10000 --context-length 256 \
  --d-model 512 --num-layers 4 --num-heads 16 --d-ff 1344 \
  --batch-size 32 --num-steps 40000 \
  --learning-rate 1e-3 --min-learning-rate 1e-4 --warmup-iters 1000 \
  --checkpoint-dir out/ckpt --log-file out/train.log

# 生成文本
uv run python generate.py
```

## 数据

TinyStories 与 OpenWebText 放在 `data/` 下，数据集、编码后的 `.npy` 与 checkpoint 不提交仓库。

```bash
mkdir -p data && cd data

wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt

wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz
gunzip owt_train.txt.gz
wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz
gunzip owt_valid.txt.gz
```

## 仓库结构

```
cs336_basics/          核心实现（tokenizer、nn、model、train_model、optimizer、data、checkpoint、decoding）
train.py               训练循环
prepare_tinystories.py TinyStories 编码
prepare_owt.py         OpenWebText 编码
generate.py            文本生成
experiments/           每个实验的 cmd.txt 与 train.log
figures/               实验曲线（fig01~fig09）
REPORT.md              整理后的实验报告
ANSWERS.md             书面题回答
experiments.md         实验原始记录
```

## 待完成

- （可选）lr=100 的 NaN 级发散实验；
- 实验报告与 README 的最终定稿与提交。

## Git 提交

```bash
git add -A
git commit -m "feat(...): ..."
git push origin lab5-work
git log --oneline --decorate -5
```
