# TAAC 2026 PCVR Baseline Notes

本文档整理两部分内容：

1. baseline 数据与模型结构解析
2. 当前代码中已经尝试过的优化、保留配置和回退项

## 1. 数据部分解析

### 1.1 数据组织

每一行是一个用户样本，主要包含三类特征：

- `user_int` / `user_dense`：用户侧非序列特征
- `item_int` / `item_dense`：物品侧非序列特征
- `seq`：用户历史行为序列，分为 `seq_a`、`seq_b`、`seq_c`、`seq_d` 四个域

每个序列域内部由多个 side info 特征组成。同一个用户在同一个域内，各 side info 列长度一致，可以理解为：

```text
(seq_len, side_info_feat)
```

序列是倒序排列：

```text
越靠前的行为越接近当前时间
越靠后的行为越远离当前时间
```

### 1.2 序列截断

baseline 不会使用完整历史序列，而是通过 `seq_max_lens` 截断：

```text
seq_a:256, seq_b:256, seq_c:512, seq_d:512
```

当前原始逻辑等价于：

```python
seq = raw_seq[:max_len]
```

也就是只取最近窗口。

根据 `demo_1000.parquet` 的统计，很多用户序列远长于默认窗口：

| domain | 平均长度 | 默认 max_len | 超过 max_len 比例 |
|---|---:|---:|---:|
| seq_a | 701 | 256 | 71.9% |
| seq_b | 571 | 256 | 62.4% |
| seq_c | 449 | 512 | 26.6% |
| seq_d | 1100 | 512 | 71.8% |

其中 `seq_d` 损失尤其明显，默认截断会丢掉大量 `7d-30d` 历史行为。

### 1.3 时间特征

baseline 原始时间特征主要是：

```text
当前样本 timestamp - 历史行为 timestamp -> time delta -> bucket -> embedding
```

时间 bucket embedding 会加到序列 token 上，作为时间偏移。

当前代码在此基础上做过增强：

- 保留旧 `time bucket`
- 增加 `log delta`
- 增加 Fourier 周期特征
  - 1 小时周期
  - 1 天周期
  - 1 周周期
- 增加 context gate，让时间特征根据当前样本上下文调整注入强度

这部分目前保留。

## 2. 模型结构解析

### 2.1 NS Tokenizer

NS 表示 non-sequence。

`NS Tokenizer` 的作用是把用户侧和物品侧非序列特征编码成 token：

```text
user/item sparse embedding -> concat/group/split -> FFN -> d_model token
```

代码里支持两种方式：

- `group`：根据 `ns_groups.json` 手工分组
- `rankmixer`：把拼接后的 embedding 按 token 数切分，再映射到 `d_model`

当前使用的是：

```bash
--ns_tokenizer_type rankmixer
--user_ns_tokens 5
--item_ns_tokens 2
```

### 2.2 Seq Tokenizer

序列每个时间点的 side info 会分别 embedding，然后拼接，最后通过 FFN 映射成一个序列 token：

```text
side info embeddings -> concat -> projection -> seq token
```

再叠加时间特征。

### 2.3 QueryGenerator

`SeqQueryGenerator` 会为每个序列域生成 `num_queries` 个 q-token。

原始逻辑大致是：

```text
NS tokens + seq mean pool -> q-token
```

这也是模型篇 PDF 中指出的一个潜在瓶颈：`mean pool` 会损失大量序列信息。

### 2.4 HyFormer Block

每个 block 主要包含三部分：

1. `seq_encoder`
   - `swiglu`
   - `transformer`
   - `longer`
2. q-token 对序列 token 做 cross attention
3. q-token 与 NS token 进入 RankMixer 做 token mixing

当前主配置仍使用：

```bash
--seq_encoder_type transformer
```

### 2.5 RankMixer

RankMixer 是无参 token mixing：

```text
(B, T, D) -> reshape/swap -> (B, T, D)
```

要求 `d_model % T == 0`。

当前配置：

```text
num_queries = 2
num_sequences = 4
user_ns_tokens = 5
item_ns_tokens = 2
user_dense_token = 1

T = 2 * 4 + 5 + 2 + 1 = 16
d_model = 64
64 % 16 == 0
```

## 3. 当前保留的有效改动

### 3.1 去掉 RoPE

早期尝试过 `--use_rope`，效果不好，当前已去掉。

### 3.2 时间特征增强

当前保留：

```text
bucket + log delta + Fourier periodic features + context gate
```

不再启用：

```bash
--use_time_attn_bias
```

因为注意力偏置效果不好。

### 3.3 Token Dropout

当前保留：

```bash
--ns_token_dropout 0.05
--seq_token_dropout 0.03
```

作用：

- `ns_token_dropout`：训练时随机丢部分非序列 token
- `seq_token_dropout`：训练时随机丢部分有效序列 token

该改动有提升。

### 3.4 Item Residual Cross

当前保留：

```bash
--item_cross_type mlp
```

作用：让 item token 通过轻量 MLP residual 吸收 user-side context。

尝试过：

```bash
--item_cross_type attn
```

效果不好，因此回到 `mlp`。

### 3.5 Full Seq Pool for QueryGenerator

已尝试，当前不启用：

```bash
--use_full_seq_pool
--seq_pool_max_lens seq_a:1024,seq_b:1024,seq_c:1024,seq_d:1536
```

设计目标：

```text
更长历史序列只用于生成 q-token
HyFormer block 仍然只使用原始 256/512 主序列
```

也就是：

```text
pool 序列:
  长序列 -> embedding -> masked mean pool -> QueryGenerator

主序列:
  256/512 -> embedding -> seq encoder -> cross attention -> RankMixer
```

设计上的好处：

- q-token 能看到更完整的用户历史概貌
- 不增加 block 内 attention 长度
- 不改变 RankMixer 的 token 数 `T`
- pool 序列有独立 `len/mask`，padding 不会参与 mean pool

实际结果：没有明显提升，且会增加 embedding 计算和数据传输开销，因此已从 `run.sh` 主配置移除。代码保留为可选开关，后续如果要复查可以重新打开。

如果复查时显存或速度压力较大，可以降低为：

```bash
--seq_pool_max_lens seq_a:768,seq_b:768,seq_c:768,seq_d:1024
```

### 3.6 Time-Aware History Sampling

已尝试，当前不启用：

```bash
--use_time_aware_history_sample
```

设计目标：

```text
不增加 token 数
不改模型结构
仍然使用 seq_a/b=256, seq_c/d=512
只改变进入窗口的历史行为选择
```

原始逻辑是只取最近窗口：

```python
raw_seq[:max_len]
```

当前采样逻辑：

```text
seq_a: 最近 224 + 从 >30d 老历史中均匀采样 32
seq_b: 最近 224 + 从 >30d 老历史中均匀采样 32
seq_c: 最近 480 + 从 >30d 老历史中均匀采样 32
seq_d: 最近 448 + 从 7d-30d 历史中均匀采样 64
```

所有 side info 和 timestamp 使用同一组索引，保证行为与时间对齐。采样是 deterministic 的，不使用随机数，因此训练和推理一致。

如果目标时间段候选不足，会退化为从剩余老历史中均匀采样；如果序列本身没有超过 `max_len`，则保持原逻辑。

实际结果：没有明显提升。可能原因是它用远历史替换掉了一部分最近行为，和当前已有效的 `seq_token_dropout`、增强时间特征、item MLP cross 组合后，短期强信号被削弱。

### 3.7 Recent Query Pool

已尝试，当前不启用：

```bash
--use_recent_query_pool
```

设计目标：

```text
不改变输入序列
不增加 block token 数
只增强 QueryGenerator 的 seq_pool
```

原始 QueryGenerator 主要使用：

```text
seq mean pool
```

当前改为 residual 形式：

```text
seq_pool = mean_pool + MLP(mean_pool, recent_32_mean, latest_token)
```

其中最新行为是序列第 0 个 token，因为数据是倒序排列。该 residual 的最后一层使用 0 初始化，所以训练开始时等价于旧逻辑，模型可以自己学习是否使用最近窗口信息。

实际结果：和当前主干搭配效果不好，已从 `run.sh` 主配置移除。

### 3.8 Dense Log Norm

当前新增并启用：

```bash
--use_dense_log_norm
```

设计目标：

```text
不改模型结构
只修正高量级 dense 特征的输入尺度
减少 user_dense token 内部的尺度污染
```

样例数据中，`user_dense_feats_62-66` 数值量级明显大于其它 dense 向量：

```text
user_dense_feats_61 / 87 / 89 / 90 / 91: 均值接近 0
user_dense_feats_62-66: 均值约 1e5 级
```

当前只对这些 count-like dense fid 做 signed log1p：

```text
62, 63, 64, 65, 66
```

变换形式：

```python
x = sign(x) * log1p(abs(x)) / 20
```

训练和推理数据处理已同步。

## 4. 已尝试但当前不建议启用的改动

### 4.1 Time Attention Bias

开关：

```bash
--use_time_attn_bias
```

结论：效果不好。

可能原因：

- 主要作用在窗口内部
- 当前更大的问题是大量远历史没有进入模型
- bias 可能干扰已有 attention 学习

### 4.2 Target-Aware Sequence Pooling

结论：效果不好。

可能原因：

- item target 参与 pooling 后噪声较大
- 当前模型的 q-token / cross attention 已经有目标相关检索能力
- 额外 attention pooling 容易过拟合

### 4.3 Item Cross Attention

开关：

```bash
--item_cross_type attn
```

结论：不如 MLP 版。

### 4.4 Residual Gate

对 item residual cross 加 gate 后效果不好，已回退。

### 4.5 Item ID Dropout

开关：

```bash
--item_id_dropout
```

结论：效果不好。

可能原因：高频 item/id 特征本身是强信号，随机丢弃会伤害匹配能力。

### 4.6 DCN / CrossNet Head

开关：

```bash
--use_dcn_head
```

结论：效果不好，已从 `run.sh` 移除。

### 4.7 OOV 单独 Bucket

开关：

```bash
--use_oov_bucket
```

结论：效果较差。

可能原因：当前 OOV 映射到 padding 0 反而是更强的正则；单独 OOV embedding 会引入不稳定噪声。

### 4.8 Item Frequency Residual

开关：

```bash
--use_item_freq_bucket
```

结论：略有掉分，目前不启用。

### 4.9 Multi-Window Time Summary

开关：

```bash
--use_time_window_summary
```

结论：效果不好，当前不启用。

### 4.10 User Pair Dense

开关：

```bash
--use_user_pair_dense
```

结论：效果不好，当前不启用。

## 5. 当前 run.sh 主配置

```bash
python3 -u "${SCRIPT_DIR}/train.py" \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 \
    --item_ns_tokens 2 \
    --num_queries 2 \
    --ns_token_dropout 0.05 \
    --seq_token_dropout 0.03 \
    --item_cross_type mlp \
    --use_dense_log_norm \
    --num_epochs 10 \
    --ns_groups_json "" \
    --emb_skip_threshold 1000000 \
    --num_workers 8 \
    "$@"
```

## 6. 后续优先尝试方向

优先级从高到低：

1. 验证 `use_dense_log_norm` 是否提升
2. 如果有效，再微调 `dense_log_norm_scale`，例如 10/20/40
3. 调整 NS token 分配
   - 当前：`user=5, item=2`
   - 可试：`user=4, item=3`
4. 暂时不要继续叠加 DCN、time bias、OOV、item freq、user pair dense、full seq pool、time-aware history sample 等已掉分模块
