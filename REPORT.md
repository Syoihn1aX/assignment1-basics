# CS336 Assignment 1 实验报告（TinyStories 部分）

环境：单张 RTX 4090（24GB），Python 3.12，torch 2.6.0+cu124，CUDA 12.4。
所有对照实验使用相同随机种子（42）、相同总步数（40,000）和相同数据（TinyStories，10K BPE，
541,231,656 训练 token / 5,465,905 验证 token）。

---

## 1. 基线模型

### 配置

| 项目 | 值 |
|---|---|
| vocab / context | 10,000 / 256 |
| d_model / layers / heads / d_ff | 512 / 4 / 16 / 1344 |
| 参数量 | 约 22.7M |
| batch × context | 32 × 256 = 8,192 token/步 |
| 总步数 / 总 token | 40,000 / 327,680,000 |
| 优化器 | AdamW，lr 1e-3 → 1e-4，warmup 1,000，weight decay 0.01 |
| 梯度裁剪 | 全局 L2 范数，1.0 |
| 耗时 | 约 41 分钟（16.4 步/秒，约 13.4 万 token/秒） |

### 命令

```bash
uv run python train.py \
  --train-data data/train_tokens.npy \
  --valid-data data/valid_tokens.npy \
  --vocab-size 10000 --context-length 256 \
  --d-model 512 --num-layers 4 --num-heads 16 --d-ff 1344 \
  --batch-size 32 --num-steps 40000 \
  --eval-interval 1000 --eval-iters 20 --save-interval 2000 \
  --learning-rate 1e-3 --min-learning-rate 1e-4 --warmup-iters 1000 \
  --weight-decay 0.01 --max-grad-norm 1.0 \
  --checkpoint-dir out/ckpt_ts_40k --log-file out/train_ts_40k.log
```

### 结果

- 训练 loss：9.30 → 1.390
- 最终验证 loss：**1.322**（perplexity **3.75**）
- 最佳验证 loss：**1.307** @ step 38,000（perplexity 3.70）

![baseline loss](figures/fig01_baseline_loss.png)

![baseline lr](figures/fig02_baseline_lr.png)

**结论**：前 10k 步下降最快，之后稳步改善；train 与 valid 相差约 0.05~0.08，过拟合不明显。
满足作业「TinyStories 验证 loss ≤ 1.45」。

---

## 2. 消融实验

除表中“变更”一列外，其余配置与基线完全相同。

| 实验 | 变更 | 最佳 valid | 最终 valid | 最终 ppl | 备注 |
|---|---|---|---|---|---|
| 基线 | — | **1.307** | **1.322** | **3.75** | — |
| 去掉 RMSNorm，lr 1e-3 | `--norm-type none` | — | — | — | step≈3000 发散 |
| 去掉 RMSNorm，lr 1e-4 | `--norm-type none --learning-rate 1e-4` | 1.662 | 1.678 | 5.36 | 稳定但明显更差 |
| post-norm | `--norm-placement post` | 1.314 | 1.331 | 3.78 | 略差 |
| NoPE | `--pos-emb nope` | 1.369 | 1.386 | 4.00 | 明显更差 |
| SiLU FFN | `--ffn-type silu --d-ff 2048` | 1.311 | 1.328 | 3.77 | 与基线接近 |

![ablations](figures/fig05_ablations.png)

### 去掉 RMSNorm 的发散过程

`--norm-type none --learning-rate 1e-3`：loss 在 2.2~10.5 之间剧烈震荡，
裁剪前梯度范数从 ~0.5 升到 327 / 381 / 478，随后在 step ≈ 3,000 出现非有限值，
被训练脚本的有限性检查终止。

![norm none loss](figures/fig06_norm_none_loss.png)

![norm none grad norm](figures/fig07_norm_none_gradnorm.png)

**结论**：

- RMSNorm 对训练稳定性至关重要：去掉后基线学习率直接发散，降 10 倍到 1e-4 才能跑完，
  且最终 ppl 5.36 远差于基线 3.75；
- pre-norm 略优于 post-norm（1.322 vs 1.331）；
- NoPE 明显变差（1.386），说明 RoPE 提供的位置信息有实质作用；
- SiLU 与 SwiGLU 在参数量对齐后几乎等价（1.328 vs 1.322）。

---

## 3. 学习率扫描

固定 40k 步，只改峰值学习率（cosine 衰减到 1e-4）：

| 峰值 lr | 最佳 valid | 最终 valid | 最终 ppl |
|---|---|---|---|
| 1e-4 | 1.4326 | 1.4460 | 4.25 |
| 3e-4 | 1.3537 | 1.3690 | 3.93 |
| **1e-3** | **1.3071** | **1.3219** | **3.75** |
| 3e-3 | 1.9245 | 1.9579 | 7.08 |

![lr sweep](figures/fig03_lr_sweep.png)

### 极端学习率（1e-2 / 3e-2）

| 峰值 lr | 最终 valid | 最终 ppl | 裁剪前梯度范数峰值 |
|---|---|---|---|
| 1e-2 | 2.4466 | 11.55 | 11,240 |
| 3e-2 | 2.9707 | 19.51 | 2,285 |

两者初期 loss 先上升，之后只能缓慢下降、始终无法回到基线水平。梯度裁剪（1.0）阻止了 NaN，
但裁剪前范数峰值超过 1 万，说明优化已严重不稳定。

![极端学习率](figures/fig08_lr_extreme.png)

![极端学习率梯度](figures/fig09_lr_extreme_gradnorm.png)

关闭梯度裁剪（`--max-grad-norm 1e9`）后：

| lr | 最后 valid | 最后 ppl | 现象 |
|---|---|---|---|
| 3e-2 | 4.1135 | 61.2 | loss 停滞，无 NaN |
| 1e-1 | 4.5382 | 93.5 | loss 更高，无 NaN |
| 10 | 9.21034 | 10000 | 崩溃为均匀分布，梯度为 0 |

![关闭裁剪](figures/fig10_noclip_loss.png)

**结论**：最佳学习率在 **1e-3** 附近；1e-4 欠拟合；3e-3 起显著退化；1e-2 以上进入发散区。
由于交叉熵数值稳定、AdamW 对梯度归一化，失败模式表现为「初期 loss 上升 → 停滞或崩溃为均匀
分布」，而不是 NaN。梯度裁剪只是防止数值爆炸，不能挽救收敛质量。

---

## 4. Batch size 扫描

固定约 2,000 万 token 预算（`steps = 20M / (batch × 256)`）：

| batch | 步数 | 最佳 valid | 最终 valid | 最终 ppl | 每步耗时 | 吞吐 |
|---|---|---|---|---|---|---|
| 1 | 78,125 | 2.4714 | 2.4946 | 12.12 | 0.031 s | ~1.0k token/s |
| 8 | 9,766 | **1.7233** | 1.8325 | 6.25 | 0.040 s | ~51k token/s |
| 32 | 2,441 | 1.7483 | **1.7601** | **5.81** | 0.064 s | ~128k token/s |
| 64 | 1,221 | 1.8439 | 1.8439 | 6.32 | 0.121 s | ~135k token/s |

![batch sweep](figures/fig04_batch_sweep.png)

**结论**：吞吐随 batch 增大到 128~135k token/s 后饱和；固定 token 预算下 batch 8~32 最优，
batch 1 因梯度噪声过大明显更差，batch 64 因更新次数太少略差。batch 32 是较好的折中。

---

## 5. 文本生成

- checkpoint：`01_ts_40k_16heads/ckpt/best.pt`（step 38,000，valid 1.307）
- prompt：`Once upon a time`，temperature 0.8，top-p 0.9，最多 256 token

> Once upon a time, there was a little girl named Lily. She had a big, red ball.
> One day, she went outside to play with her ball. She was very happy. While playing,
> Lily threw the ball very high. ... Then, a bird came down from the sky. The bird had
> the ball in its beak. The bird gave the ball back to Lily. ... They played together
> every day. `<|endoftext|>`

**结论**：文本语法正确、有完整故事结构，并在文档边界自然产生 `<|endoftext|>`。
影响质量的因素：温度（低→保守重复，高→随机出错）、top-p（截断低概率词，越低越单调）、
模型规模与训练步数。

---

## 6. 结论汇总

1. 基线模型在 TinyStories 上达到 valid 1.322 / ppl 3.75，满足作业要求（≤1.45）。
2. 归一化是训练稳定性的关键：去掉 RMSNorm 后基线学习率发散，降 lr 才能训练但效果变差。
3. pre-norm 优于 post-norm；RoPE 有实质收益；SwiGLU 与 SiLU 在本规模下等价。
4. 最佳学习率约 1e-3，过大（3e-3）显著退化，过小（1e-4）欠拟合。
5. batch 32 在吞吐与收敛之间较平衡；batch 1 不可取。

---

## 7. OpenWebText（32K 词表）

用 OWT 训练集训练 32K BPE，编码 27.27 亿 token，然后用与 TinyStories 完全相同的架构、步数
（40k）、batch 与优化器训练。

| 项目 | TinyStories | OpenWebText |
|---|---|---|
| 词表大小 | 10,000 | 32,000 |
| 训练 token | 5.41 亿 | 27.27 亿 |
| 40k 步覆盖比例 | 约 60% | 约 12% |
| 最终 valid loss | **1.322** | **3.8395** |
| 最终 perplexity | **3.75** | **46.50** |
| 最佳 valid loss | 1.307 | 3.8167（@38k） |

![OWT loss](figures/fig11_owt_loss.png)

### 生成样例（T=0.8，top-p=0.9，256 token）

> Once upon a time, the starting point was the need to make sure that the fact that the
> metric system is alive has to be designed to do so, at least in the end. ...
> If you are a "buyer" that is, for example, a "buyer" that is using a "buyer" that is not
> used, you should be able to make sure that the market can run that. ...

语法基本正确，但语义发散、主题跳跃、措辞重复。

### 为什么同样预算下 OWT 明显更差

1. **数据熵更高**：网页文本主题杂、噪声多（拼写/格式/口语），不可约的 loss 本身就高；
2. **词表更大**：32K 词表使初始 loss 从 `ln(10000)=9.21` 变为 `ln(32000)=10.37`，
   且每个 token 携带的信息更少（压缩率 4.39 vs 4.10 bytes/token）；
3. **数据覆盖不足**：40k 步 = 3.27 亿 token，只覆盖 27.27 亿 token 的约 **12%**
   （TinyStories 约 60%），模型见过的高频模式远少于 TinyStories；
4. 结果是模型只学到局部语法，长程语义与主题一致性明显弱于 TinyStories 模型。

## 8. 待完成

- （可选）lr=100 的 NaN 级发散实验；
- README、`ANSWERS.md`、`experiments.md` 的最终定稿与提交。

> 图片位于 `figures/`：fig01~fig07。实验命令与原始日志见 `experiments/<名字>/`。
