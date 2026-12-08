# CS336 Assignment 1 书面题回答

个人仓库：<https://github.com/Syoihn1aX/assignment1-basics>（分支 `lab5-work`）

说明：本文档按作业 PDF 的章节组织，`[待补]` 标记的条目依赖尚未完成的实验。
计算类答案基于本人实现（嵌入与输出头不共享），数值为纸上核算结果；实验类答案来自本人日志。

---

## 2.1 Unicode

### unicode1

(a) `chr(0)` 返回 U+0000（NULL）字符，即 `'\x00'`。

(b) `repr()` 把它显示成转义形式 `'\x00'`，而 `print()` 会原样输出一个不可见的 NUL 字节。

(c) 它可以是 Python 字符串中的一个普通字符（`len` 为 1），但终端、日志、C 字符串等下游会把
NUL 当作字符串终止符，导致显示截断、内容丢失或解析异常。

### unicode2

(a) UTF-8 是变长编码，ASCII 字符只占 1 字节且与 ASCII 完全兼容，没有字节序问题；
UTF-16/UTF-32 对英文也要 2/4 字节，空间浪费大，并且存在大端/小端之分，还会在 ASCII 文本中
产生大量 `\x00` 字节。对以英文为主的语料，UTF-8 能显著减小数据体积，也更适合字节级 BPE。

(b) 该函数对每个字节单独调用 `decode("utf-8")`，而 UTF-8 的一个字符可能由 2~4 个字节组成，
逐字节解码会把一个字符拆成多个非法片段。例如 `"é".encode("utf-8")` 是 `b"\xc3\xa9"`，
正确解码得到 `"é"`，该函数会抛出 `UnicodeDecodeError`（或在 `errors="replace"` 下得到 `"Ã©"`）。

(c) `b"\xff\xff"`：`0xFF` 在 UTF-8 中永远不是合法的起始字节，因此它不能解码成任何 Unicode
字符（会抛 `UnicodeDecodeError: invalid start byte`）。

---

## 2.5 BPE Tokenizer

### train_bpe_tinystories

(a) 在 TinyStories 上训练 vocab 10,000 的 BPE（特殊 token `<|endoftext|>`），已序列化到
`out/tok_10k.pt`。词表中最长的 token 是 `b' accomplishment'`（15 字节）。

这合理：TinyStories 用词简单，最长的合并单元是多字母常用词且带前导空格，说明 BPE 把
"空格 + 单词"这一常见模式压成了一个 token，符合预期。

训练时间 / 内存峰值：`[待补：用 /usr/bin/time -v 重跑一次记录]`

(b) profile 结论：`[待补：cProfile 结果]`

### train_bpe_expts_owt

`[待补：OWT 训练 32K 词表后填写]`

---

## 2.6 Tokenizer 编解码

### tokenizer_experiments

(a) 用各自的 tokenizer 编码各自的数据：TinyStories **4.10 bytes/token**（10K 词表），
OpenWebText **4.39 bytes/token**（32K 词表）。OWT 的文本更长、重复模式更集中，词表更大，
因此压缩率更高。

(b) 用 TinyStories 的 10K tokenizer 编码 OWT 文本，压缩率只有 **3.24 bytes/token**，
比 OWT 自己的 32K tokenizer（4.39）差约 **26%**：大量网页常用词、专有名词和格式符号
被拆成多个 token，说明词表与语料分布不匹配会显著增加序列长度。

(c) 实测吞吐（单线程）：

- OWT 32K tokenizer 编码 OWT 文本：**1.13 MB/s**，据此编码 Pile（825GB）约
  `825e9 / 1.13e6 ≈ 730,000 秒 ≈ 203.6 小时`；
- TinyStories 10K tokenizer 编码 TinyStories 文本：约 **12 MB/s**，Pile 约 **19.1 小时**。

两者差异主要来自 32K 词表的合并轮数更多（每个 pre-token 需要更多次 BPE 迭代），
而不是实现本身的复杂度差异。

(d) 词表大小为 10,000（OWT 为 32,000），都远小于 65,536，因此用 `uint16` 即可无损表示所有
token id，每个 token 只占 2 字节；相比 `int32/int64` 节省一半到四分之三的存储与内存带宽，
同时不损失任何信息。

---

## 3 Transformer 资源核算

### transformer_accounting

记 `V = vocab_size`，`d = d_model`，`L = num_layers`，`d_ff`，`T = context_length`。
本实现中输入嵌入与输出头**不共享**，RMSNorm 每层有两个可学习向量。

**(a) 参数量与显存**

```
总参数 = 2·V·d + L·(4d² + 3·d·d_ff + 2d) + d
```

GPT-2 XL（V=50,257，d=1,600，L=48，d_ff=4,288）：

```
嵌入 + 输出头     2 × 50,257 × 1,600      = 160,822,400
每层注意力        4 × 1,600²               =  10,240,000
每层 SwiGLU       3 × 1,600 × 4,288        =  20,582,400
每层两个 RMSNorm  2 × 1,600                =       3,200
每层合计                                    =  30,825,600
48 层                                       = 1,479,628,800
final RMSNorm                               =       1,600
总参数                                      = 1,640,452,800 ≈ 1.64 × 10⁹
```

fp32 加载显存 = `1.64e9 × 4 B ≈ 6.56 GB`。

**(b) 前向 FLOPs**

矩阵乘法按 `2·m·n·k` 计算：

```
每层：
  QKV 投影     3 × 2·T·d²      = 6Td²
  输出投影      2·T·d²          = 2Td²
  QKᵀ          2·T²·d
  attention·V   2·T²·d
  SwiGLU 三个矩阵 3 × 2·T·d·d_ff = 6T·d·d_ff
  小计：8Td² + 4T²d + 6T·d·d_ff

总计 = L·(8Td² + 4T²d + 6T·d·d_ff) + 2T·d·V（lm head）+ 2T·d（final norm）
```

T = 1,024 时：

| 组件 | FLOPs | 占比 |
|---|---|---|
| 注意力投影（QKV + 输出） | 1,006.6 GFLOPs | 28.6% |
| 注意力分数（QKᵀ + AV） | 322.1 GFLOPs | 9.2% |
| SwiGLU | 2,023.3 GFLOPs | 57.5% |
| lm head | 164.7 GFLOPs | 4.7% |
| 合计 | **3,517 GFLOPs ≈ 3.52 TFLOPs** | 100% |

**(c)** SwiGLU 占比最大（约 57.5%），其次是注意力投影（28.6%）；注意力分数项在 T=1024 时
只占 9.2%。

**(d) 不同规模**

| 模型 | 参数量 | fp32 显存 | 前向 FLOPs | 投影 | 分数 | SwiGLU | 输出头 |
|---|---|---|---|---|---|---|---|
| GPT-2 small（12L, 768d, 12H, 3072ff） | 0.190B | 0.76 GB | 0.350 TFLOPs | 16.6% | 11.1% | 49.7% | 22.6% |
| GPT-2 medium（24L, 1024d, 16H, 4096ff） | 0.506B | 2.02 GB | 1.033 TFLOPs | 20.0% | 10.0% | 59.9% | 10.2% |
| GPT-2 large（36L, 1280d, 20H, 5120ff） | 1.072B | 4.29 GB | 2.258 TFLOPs | 21.4% | 8.6% | 64.2% | 5.8% |
| GPT-2 XL（48L, 1600d, 25H, 4288ff） | 1.640B | 6.56 GB | 3.517 TFLOPs | 28.6% | 9.2% | 57.5% | 4.7% |

模型变大时，SwiGLU 的占比总体上升、输出头占比下降（因为嵌入矩阵相对变小）；XL 的投影占比
反而比 large 高，是因为其 `d_ff/d` 比例（2.68）明显小于 large（4.0）。

**(e) context 扩到 16,384**

| 组件 | T=1024 | T=16384 |
|---|---|---|
| 总 FLOPs | 3.52 TFLOPs | **133.6 TFLOPs（38×）** |
| 注意力投影 | 28.6% | 12.1% |
| 注意力分数 | 9.2% | **61.7%** |
| SwiGLU | 57.5% | 24.2% |
| lm head | 4.7% | 2.0% |

注意力分数项与 `T²` 成正比（涨 256 倍），其余项与 `T` 成正比（涨 16 倍），因此长上下文下
注意力点积开始主导，总 FLOPs 增长 38 倍。

---

## 4 训练

### learning_rate_tuning

用 handout 的 toy SGD（`weights = 5·randn(10,10)`，loss = `mean(w²)`，更新规则
`w ← w - lr/√(t+1) · grad`），各跑 10 步：

| 步 | lr=1 | lr=10 | lr=100 | lr=1000 |
|---|---|---|---|---|
| 0 | 26.27 | 26.27 | 26.27 | 26.27 |
| 1 | 25.23 | 16.81 | 26.27 | 9,484 |
| 2 | 24.52 | 12.39 | 4.507 | 1.64e6 |
| 3 | 23.96 | 9.697 | 0.1079 | 1.82e8 |
| 4 | 23.48 | 7.855 | 1.14e-16 | 1.48e10 |
| 5 | 23.06 | 6.513 | 1.27e-18 | 9.32e11 |
| 6 | 22.69 | 5.492 | 4.29e-20 | 4.78e13 |
| 7 | 22.35 | 4.693 | 2.56e-21 | 2.06e15 |
| 8 | 22.03 | 4.053 | 2.19e-22 | 7.58e16 |
| 9 | 21.74 | 3.531 | 2.44e-23 | 2.44e18 |

结论：lr 增大时初期下降更快（1e1、1e2 明显快于 1）；**lr=1e2 最快收敛**（第 5 步已接近 0）；
**lr=1e3 直接发散**，loss 指数增长。原因是该 toy 例子的有效步长为 `lr/√(t+1)`，当它超过
二次损失的稳定阈值时更新会越过最优点并放大。

### adamw_accounting

**(a) 峰值显存分解**（N 为参数量，fp32 每个数 4 字节）

```
参数：        4N
梯度：        4N
优化器状态：   8N（一阶矩 m 与二阶矩 v 各 4N）
激活值：      按 handout 列出的组件逐项累计
```

激活值（元素数，单条序列）：

```
每层： 2·T·d（两个 RMSNorm）
      + 3·T·d（QKV）
      + 2·H·T²（QKᵀ 与 softmax）
      + T·d（加权求和）
      + T·d（输出投影）
      + 4·T·d_ff（W1、W3、SiLU、逐元素乘）
      + T·d（W2）
      = 8Td + 4T·d_ff + 2H·T²
最终： T·d（final RMSNorm）+ T·V（logits）+ T·V（cross-entropy）
```

总激活字节数 = `4 · [ L·(8Td + 4T·d_ff + 2H·T²) + T·d + 2T·V ]`。

**(b) 代入 GPT-2 XL**（V=50,257，d=1,600，L=48，d_ff=4,288，H=25，T=1,024）：

```
参数 + 梯度 + 优化器状态 = 16N = 16 × 1.640e9 ≈ 26.25 GB   （记为 b）
激活值 = 4 × [48 × (8×1024×1600 + 4×1024×4288 + 2×25×1024²)
              + 1024×1600 + 2×1024×50257]  ≈ 16.37 GB / 每条序列   （记为 a）
```

即 `总显存 ≈ 16.37·B + 26.25 GB`。在 80GB 下：

```
B_max = (80 − 26.25) / 16.37 ≈ 3.3 → 最大 batch ≈ 3 条序列
```

（该结果假设不做激活重算、不做混合精度，且按 handout 的简化逐组件计账。）

**(c)** AdamW 是逐元素运算，每个参数每步约 10 次标量运算，因此约 `10N ≈ 1.6 × 10¹⁰ FLOPs/步`，
与前向/反向相比可忽略。

**(d)** 每步前向 FLOPs（batch 1024，T=1024）= `1024 × 3.517e12 ≈ 3.60e15`；
反向按 2 倍计，总 `≈ 1.08e16` FLOPs/步；400K 步共 `≈ 4.32e21` FLOPs。

H100 在 50% MFU 下有效算力 `495e12 × 0.5 = 2.475e14 FLOP/s`：

```
时间 = 4.32e21 / 2.475e14 ≈ 1.75e7 秒 ≈ 4,850 小时 ≈ 202 天
```

---

## 7 实验

### experiment_log

实验追踪代码：`train.py` 每步输出 `step / train_loss / valid_loss / perplexity / lr /
grad_norm / tokens / time`，并写入独立日志；每个实验的命令与日志存放在 `experiments/<名字>/`。

实验记录文档：`experiments.md`（`[待整理：消融、扫描、OWT 实验完成后补全]`）。

### learning_rate

**(a) 扫描结果**（固定 40k 步、batch 32 × ctx 256，只改峰值学习率，cosine 衰减到 1e-4）：

| 峰值 lr | 最佳 valid | 最终 valid | 最终 ppl |
|---|---|---|---|
| 1e-4 | 1.4326 | 1.4460 | 4.25 |
| 3e-4 | 1.3537 | 1.3690 | 3.93 |
| **1e-3** | **1.3071** | **1.3219** | **3.75** |
| 3e-3 | 1.9245 | 1.9579 | 7.08 |

搜索策略：先按 3 倍步长在 `1e-4 ~ 3e-3` 上粗扫，发现 1e-3 明显最优；随后在
`3e-4 ~ 3e-3` 之间细化。基线模型（lr 1e-3）验证 loss **1.322**，满足 ≤ 1.45 的要求。

**(b) 发散边缘**：继续把 lr 提高到 1e-2 和 3e-2（均配合梯度裁剪 1.0）：

| 峰值 lr | 最终 valid | 最终 ppl | 裁剪前梯度范数峰值 |
|---|---|---|---|
| 1e-3（基线） | 1.3219 | 3.75 | ~0.28 |
| 3e-3 | 1.9579 | 7.08 | — |
| 1e-2 | 2.4466 | 11.55 | 11,240 |
| 3e-2 | 2.9707 | 19.51 | 2,285 |

1e-2 和 3e-2 都在训练初期出现 loss **上升**（1e-2：3.14 → 3.80；3e-2：4.29 → 4.39），
随后只能缓慢下降、始终无法回到基线水平，属于发散/不收敛。由于梯度裁剪（1.0）兜底，
没有出现 NaN，但裁剪前的梯度范数峰值超过 1 万，说明优化过程已严重不稳定。

因此本任务中“最佳学习率”（1e-3）与发散边缘（约 1e-2，约 10 倍）之间有明显间隔；
梯度裁剪把可“跑完”的 lr 上界推高了，但收敛质量在 3e-3 之后迅速崩塌。

关闭梯度裁剪（`--max-grad-norm 1e9`）后，失败模式仍然不是 NaN，而是：

- lr=3e-2：loss 升到 4.11（ppl 61）后停滞；
- lr=1e-1：loss 升到 4.54（ppl 93）后停滞；
- lr=10：模型在约 1,000 步内崩溃为均匀分布，loss 恒等于 `ln(10000)=9.21034`、梯度为 0。

原因是交叉熵用 logsumexp 做了数值稳定、AdamW 又对梯度做了归一化，所以表现为“不收敛/崩溃”
而非 inf/NaN。这在作业意义上仍属于发散，报告中按实际现象描述即可。

### batch_size_experiment

固定约 2000 万 token 的预算，改变 batch size（`steps = 20M / (batch × 256)`）：

| batch | 步数 | 最佳 valid | 最终 valid | 最终 ppl | 每步耗时 | 吞吐 |
|---|---|---|---|---|---|---|
| 1 | 78,125 | 2.4714 | 2.4946 | 12.12 | 0.031 s | ~1.0k token/s |
| 8 | 9,766 | **1.7233** | 1.8325 | 6.25 | 0.040 s | ~51k token/s |
| 32 | 2,441 | 1.7483 | **1.7601** | **5.81** | 0.064 s | ~128k token/s |
| 64 | 1,221 | 1.8439 | 1.8439 | 6.32 | 0.121 s | ~135k token/s |

观察：

- **吞吐随 batch 增大而上升**，batch ≥ 32 后接近饱和（128k vs 135k token/s），
  这是大 batch 能提高 GPU 利用率、减少 Python/调度开销的直接体现；
- 但在**固定 token 预算**下，batch 1 明显最差（loss 2.47）——单样本梯度的噪声太大，
  1e-3 的学习率对小 batch 过于激进；
- batch 64 吞吐最高，却因为只有 1,221 次参数更新而 loss 略差（1.84）；
- 本任务下 **batch 32 是较好的折中**（吞吐接近饱和、更新次数足够）。

### generate

已生成样例（prompt `Once upon a time`，temperature 0.8，top-p 0.9）：

> Once upon a time, there was a little girl named Lily. ... They played together every day. `<|endoftext|>`

文本语法正确、有完整故事线，并在文档边界自然产生 `<|endoftext|>`。
影响生成质量的因素：温度（越低越保守、易重复；越高越随机、易出语法错误）与
top-p（截断低概率词，越小越安全但越单调）；此外模型规模与训练步数决定上限。
`[待补：0.3 / 0.8 / 1.3 三组温度对比]`

### layer_norm_ablation

去掉所有 RMSNorm 后，在基线学习率 1e-3 下训练**在 step ≈ 3,000 发散**：loss 在 2.2~10.5
之间剧烈震荡，裁剪前的梯度范数从 ~0.5 升到 327~478，随后出现非有限 loss 被终止。
把学习率降到 **1e-4** 后可以稳定训练完 40k 步，但最终 valid loss 为 **1.678**
（perplexity 5.36），明显差于基线的 1.322（3.75）。

结论：RMSNorm 同时影响**训练稳定性**和**优化效率**——去掉后必须大幅降低学习率才能不炸，
而且即使稳定下来，收敛质量也显著变差。学习曲线见 `experiments/02_*` 与 `03_*` 的日志。

### pre_norm_ablation

post-norm 在相同配置下完成 40k 步，最终 valid **1.331**（perplexity 3.78，最佳 1.314），
pre-norm 基线为 **1.322**（3.75，最佳 1.307）。两者都能正常训练，pre-norm 略优
（约 0.007~0.01），差距在 eval 采样噪声附近但方向与文献一致。

### no_pos_emb

去掉 RoPE（NoPE）后完成 40k 步，最终 valid **1.386**（perplexity 4.00，最佳 1.369），
比 RoPE 基线差 **0.064**。说明在本规模下，仅靠 causal mask 无法提供足够的位置信息，
RoPE 对最终 loss 有实质贡献。

### swiglu_ablation

SiLU FFN（`d_ff = 4·d_model = 2048`，参数量与 SwiGLU 对齐）完成 40k 步，最终 valid
**1.328**（perplexity 3.77，最佳 1.311），与 SwiGLU 基线 **1.322**（3.75）非常接近，
差距仅 0.006、在验证集噪声范围内。结论：在本任务和训练预算下，gating 带来的收益不明显，
SwiGLU 与 SiLU 基本等价；SwiGLU 的优势可能要在更大模型或更长训练下才显现。

### main_experiment

用与 TinyStories 完全相同的架构、步数（40k）、batch 与优化器，在 OpenWebText 上训练
（32K 词表、27.27 亿训练 token、3.27 亿 token 预算）：

| 指标 | TinyStories | OpenWebText |
|---|---|---|
| 最终 valid loss | 1.322 | **3.8395** |
| 最终 perplexity | 3.75 | **46.50** |
| 最佳 valid loss | 1.307 | 3.8167（@38k） |
| 40k 步覆盖的数据比例 | 约 60% | 约 12% |

![OWT loss](figures/fig11_owt_loss.png)

生成样例（T=0.8，top-p=0.9）：

> Once upon a time, the starting point was the need to make sure that the fact that the
> metric system is alive has to be designed to do so ... If you are a "buyer" that is,
> for example, a "buyer" that is using a "buyer" that is not used, you should be able to
> make sure that the market can run that.

与 TinyStories 模型相比，语法仍然基本正确，但**语义发散、主题跳跃、措辞重复**。

**为什么同样预算下更差**：

1. OWT 的**数据熵更高**（网页文本主题杂、噪声多），可达到的 loss 本来就高；
2. **词表更大**（32K vs 10K），初始 loss 从 9.21 变为 10.37，每个 token 的信息量更少；
3. **数据覆盖不足**：40k 步只覆盖 27.27 亿 token 的约 **12%**，而 TinyStories 覆盖约 60%，
   模型见到的模式远少于 TinyStories；
4. 因此模型只学到局部语法，长程语义与主题一致性明显更弱。

### leaderboard

`[可选，未做]`
