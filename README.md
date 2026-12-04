# CS336 Assignment 1：从零实现 Transformer 语言模型

个人仓库：<https://github.com/Syoihn1aX/assignment1-basics>

本项目基于 Stanford CS336 Assignment 1 框架，从零实现了字节级 BPE 分词器、
Transformer 语言模型、优化器与训练基础设施，并在 TinyStories 上完成了训练与文本生成。
官方作业文档见 [`cs336_assignment1_basics.pdf`](./cs336_assignment1_basics.pdf)。

## 仓库信息

- 开发分支：`lab5-work`
- GitHub：<https://github.com/Syoihn1aX/assignment1-basics>
- 最新提交：以 `git log --oneline -1` 为准

## 新增与修改的文件

| 文件 | 类型 | 主要内容 |
| --- | --- | --- |
| `cs336_basics/tokenizer.py` | 新增 | 字节级 BPE 训练（`train_bpe`）、特殊 token 切分、`Tokenizer` 的 `encode` / `decode` / `encode_iterable` |
| `cs336_basics/nn.py` | 新增 | Linear、Embedding、SiLU、RMSNorm、SwiGLU、scaled dot-product attention、RoPE、softmax、cross-entropy 的函数式实现 |
| `cs336_basics/model.py` | 新增 | 多头自注意力（含/不含 RoPE）、Transformer Block、Transformer LM 的前向计算 |
| `cs336_basics/train_model.py` | 新增 | 上述组件的 `nn.Module` 封装：`RMSNorm`、`MultiHeadSelfAttentionWithRoPE`、`SwiGLU`、`TransformerBlock`、`TrainableTransformerLM` |
| `cs336_basics/optimizer.py` | 新增 | `AdamW`、`get_lr_cosine_schedule`（含 warmup）、`run_gradient_clipping` |
| `cs336_basics/data.py` | 新增 | `run_get_batch`：随机起点采样、输入/标签错位一位、指定 device |
| `cs336_basics/checkpoint.py` | 新增 | `run_save_checkpoint` / `run_load_checkpoint`（模型 + 优化器 + 迭代数） |
| `cs336_basics/decoding.py` | 新增 | 温度缩放 softmax、top-p（nucleus）过滤、自回归 `generate` |
| `train.py` | 新增 | 完整训练循环：命令行配置、memmap 数据加载、AdamW + cosine + 梯度裁剪、定期验证、checkpoint、日志 |
| `prepare_tinystories.py` | 新增 | 训练 tokenizer，并把 TinyStories 编码为 `uint16` 的 `.npy` 数组 |
| `generate.py` | 新增 | 加载 checkpoint，按温度 / top-p 生成文本样例 |
| `make_smoke_data.py` | 新增 | 生成随机 token，用于训练管线冒烟测试 |
| `overfit_one_batch.py` | 新增 | 单 batch 过拟合调试 |
| `tests/adapters.py` | 修改 | 把官方测试的 adapter 函数接到个人实现（测试文件本身未改动） |
| `pyproject.toml`、`uv.lock` | 修改 | 固定 `torch==2.6.0`（服务器驱动为 CUDA 12.4，2.11 的 cu130 wheel 无法使用） |
| `.gitignore` | 修改 | 忽略 `data/`、`out/`、`*.npy`、checkpoint 等大文件 |
| `README.md` | 修改 | 本说明 |

## 已实现功能

### BPE Tokenizer

- 以 256 个 UTF-8 字节作为初始词表；
- GPT-2 风格正则预分词（`regex` 模块，支持 `\p{L}`）；
- 按加权频次合并相邻 pair，同频时按 `(频次, pair)` 确定性取舍；
- 特殊 token 作为硬边界，先切分再预分词，不参与普通 merge，重叠时最长匹配优先；
- 支持 `encode`、`decode`（先拼字节再 UTF-8 解码）、`encode_iterable`（流式，内存有界）；
- 编码结果与 tiktoken 的 GPT-2 编码逐 id 一致；
- 训练实现支持 10K 词表在 1.5 秒内完成（`corpus.en`）。

### Transformer 模型

- Linear、Embedding、RMSNorm、SiLU、SwiGLU；
- 数值稳定的 scaled dot-product attention，含 causal mask；
- Rotary Positional Embedding（RoPE）；
- 多头自注意力（含/不含 RoPE）；
- pre-norm Transformer Block；
- Transformer LM，输出 `(batch, seq, vocab)` 的 logits。

### 训练与推理

- AdamW（bias correction + decoupled weight decay）；
- 带线性 warmup 的 cosine 学习率调度；
- 全局 L2 范数梯度裁剪；
- `np.memmap` 加载大规模 token 数组；
- 定期验证、保存 `best` / `latest` / 周期 checkpoint；
- 温度缩放与 top-p 采样，生成到 `<|endoftext|>` 或达到最大长度停止。

## 验证情况

在本机（macOS）与 GPU 服务器（Linux）上均运行了官方测试套件：
