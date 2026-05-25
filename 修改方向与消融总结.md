# TAAC 2026 赛后复盘：修改方向与消融总结

本文档记录本次比赛中围绕 baseline 做过的主要改动，重点总结最终表现为正向的改进、对应代码逻辑，以及无效消融带来的经验。

由于实验过程中没有统一保留每次线上分数和完整数值表，文中的效果按实际反馈记录为：

```text
有效 / 有提升：观察到正向效果，进入保留配置
还行 / 正向：观察到收益，进入最后阶段配置，但不宣称为严格最优
无提升 / 掉分：未进入最终保留配置
```

## 1. 最后保留配置

比赛结束时 `run.sh` 中的主配置为：

```bash
python3 -u "${SCRIPT_DIR}/train.py" \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 \
    --item_ns_tokens 2 \
    --num_queries 2 \
    --ns_token_dropout 0.05 \
    --seq_token_dropout 0.03 \
    --item_cross_type mlp \
    --seed 2026 \
    --num_epochs 10 \
    --ns_groups_json "" \
    --emb_skip_threshold 1000000 \
    --use_hashed_seq_emb \
    --seq_hash_bucket_size 262144 \
    --num_workers 8 \
    "$@"
```

最终保留的改动主线：

| 改动 | 配置或实现 | 实验结论 |
| --- | --- | --- |
| 时间特征增强 | bucket + log delta + Fourier + context gate | 有提升，保留 |
| Token 级正则 | `--ns_token_dropout 0.05`、`--seq_token_dropout 0.03` | 有提升，保留 |
| 轻量 user-item 交叉 | `--item_cross_type mlp` | 有提升，保留 |
| 高基数序列特征恢复 | `--use_hashed_seq_emb --seq_hash_bucket_size 262144` | 效果还行，保留 |
| 随机种子 | `--seed 2026` | 当前配置项，不单独归因于结构收益 |

最终比较清晰的结论是：

```text
有效改进不是继续堆叠复杂 attention 或新 head，
而是补充真实时间信息、做轻量正则、增加低风险交叉，
并恢复 baseline 中被直接丢弃的序列特征。
```

## 2. Baseline 结构与主要问题

### 2.1 Baseline 主流程

模型整体链路可以概括为：

```text
user/item 非序列特征 -> NS Tokenizer / RankMixer
多个行为序列 -> sequence embedding + sequence encoder
序列 pooling 与 NS token -> q-token
q-token 与各序列交互 -> HyFormer / RankMixer blocks
输出 head -> PCVR prediction
```

当前使用的 `RankMixer NS tokenizer` 将 user/item 的离散特征 embedding 拼接后切成固定数量 token：

```text
user -> 5 个 NS token
item -> 2 个 NS token
```

### 2.2 实验中暴露出的 baseline 问题

| 问题 | 表现 | 最终处理 |
| --- | --- | --- |
| 时间表达偏弱 | 仅依靠位置或简单时间桶不能完整表示真实间隔和周期性 | 增强为 bucket + log delta + Fourier |
| 模型容易依赖少数强 token | 稀疏 ID、最近行为信号强，容易过拟合 | NS/sequence token dropout |
| user-item 在进入主体模型前交互不足 | item token 对用户条件感知不直接 | item residual cross MLP |
| 超大 vocab 的 seq 字段被直接置零 | `emb_skip_threshold` 节省显存但完全丢失字段信号 | skipped seq hash embedding |
| 长历史难以直接利用 | 引入远历史容易稀释最近强行为 | 尝试失败后不进入最终配置 |

## 3. 有效改进一：真实时间特征增强

### 3.1 改动目的

广告转化预测中的行为序列并非规则等距序列。两个行为虽然相邻，但可能间隔几秒，也可能间隔几十天。因此仅用顺序位置不足以表达行为价值。

这项改动的目标是让每个历史行为 token 同时携带：

```text
离当前样本时间有多久
行为发生在小时 / 天 / 周周期的什么位置
当前 user/item context 下时间信号应注入多少
```

### 3.2 数据侧改动

涉及文件：

```text
dataset.py
infer/dataset.py
```

每个 sequence domain 额外输出三类时间输入：

```python
result[f'{domain}_time_bucket']
result[f'{domain}_time_delta']
result[f'{domain}_timestamp']
```

核心含义：

```text
time_bucket: 当前样本 timestamp 与历史行为 timestamp 的差值分桶
time_delta: 原始秒级时间差
timestamp: 历史行为发生时刻，用于提取周期特征
```

Padding 行为保持时间 bucket 为 `0`，并在模型中被 mask。

### 3.3 模型侧改动

涉及文件：

```text
model.py
infer/model.py
```

`TimeFeatureEncoder` 在最终保留的默认 `joint` 模式下包含：

```text
bucket embedding
+ log1p(time_delta) / 20
+ hour sin/cos
+ day sin/cos
+ week sin/cos
```

核心逻辑可概括为：

```python
delta_feat = torch.log1p(time_deltas.float()).unsqueeze(-1) / 20.0

for period in (3600.0, 86400.0, 604800.0):
    phase = torch.remainder(ts, period) / period * (2.0 * math.pi)
    period_feats.append(torch.sin(phase).unsqueeze(-1))
    period_feats.append(torch.cos(phase).unsqueeze(-1))

time_emb = bucket_emb(bucket_ids) + proj([delta_feat, period_feats])
```

随后使用 `TimeConditionedFusion` 将时间信息注入原始 sequence token：

```python
gate_in = torch.cat([token_emb, time_emb, context], dim=-1)
gate = 2.0 * torch.sigmoid(self.gate(gate_in))
token_emb = token_emb + gate * time_emb
```

### 3.4 效果与原因

实验结果：

```text
有提升，保留。
```

有效原因：

1. 时间间隔直接影响用户兴趣的新鲜度，`log delta` 比纯位置编码更贴合任务。
2. 小时、天、周周期能表达广告场景中常见的活跃规律。
3. 保留 bucket 的离散区间表达，同时加入连续时间信息，兼顾稳健性和细粒度。
4. Context gate 允许不同 user/item 场景对时间信号采用不同强度，不需要在 attention score 上强制施加时间偏置。

## 4. 有效改进二：NS / Sequence Token Dropout

### 4.1 改动目的

模型中稀疏 ID 与最近行为可能非常强，容易使网络过度依赖固定 token。与普通逐元素 dropout 相比，直接丢弃整个 token 更符合当前结构。

### 4.2 配置

```bash
--ns_token_dropout 0.05
--seq_token_dropout 0.03
```

涉及文件：

```text
train.py
model.py
infer/model.py
run.sh
```

### 4.3 核心实现

```python
def _token_dropout(self, tokens, p, padding_mask=None):
    if (not self.training) or p <= 0.0:
        return tokens
    keep_prob = 1.0 - p
    keep = torch.rand(tokens.shape[:2] + (1,), device=tokens.device) < keep_prob
    if padding_mask is not None:
        keep = keep | padding_mask.unsqueeze(-1)
    return tokens * keep.to(tokens.dtype) / keep_prob
```

使用位置：

```text
NS tokens 组装后执行 ns_token_dropout
sequence tokens embedding 后执行 seq_token_dropout
```

其中 sequence dropout 会保护 padding mask，不将 padding 当作有效行为处理。

### 4.4 效果与原因

实验结果：

```text
有提升，保留。
```

有效原因：

1. 减少对少数强 ID 或单一行为序列片段的记忆。
2. 提升多个 token 之间的互补利用能力。
3. 正则强度较轻，不会像 item ID dropout 那样直接破坏关键匹配信号。

## 5. 有效改进三：Item Residual Cross MLP

### 5.1 改动目的

原流程中 user 与 item 的交互主要依赖后续 block。该改动让 item token 在进入主干之前，先吸收一份轻量用户上下文。

重要约束是：

```text
不增加 token 数，不改变 RankMixer 的 T 约束。
```

### 5.2 配置

```bash
--item_cross_type mlp
```

### 5.3 核心实现

`ItemCrossFusion` 使用 item token 与聚合 user context 构造交叉输入：

```python
user_context = user_ns.mean(dim=1)

cross = torch.cat([
    item_tokens,
    user,
    item_tokens * user,
    torch.abs(item_tokens - user),
], dim=-1)

item_tokens = item_tokens + proj(cross)
```

调用位置位于 item NS token 生成之后、进入主体 sequence/query 计算之前。

### 5.4 效果与原因

实验结果：

```text
有提升，保留。
```

有效原因：

1. `item * user` 与 `abs(item - user)` 提供了直接匹配信息。
2. Residual 方式保留了原始 item 表达，不会完全被用户条件覆盖。
3. 相比 cross attention，MLP 的容量更克制，和当前数据规模及已有主干更匹配。
4. 不新增 token，不扰动后续 RankMixer token 布局。

## 6. 有效改进四：Skipped Sequence Hash Embedding

### 6.1 Baseline 中的问题

当前配置使用：

```bash
--emb_skip_threshold 1000000
```

其原本作用是节省高基数 embedding 的显存。当某个 sequence side feature 的 vocab 大于阈值时，baseline 不再创建 embedding，并在 forward 时用零向量代替。

日志中曾观察到：

```text
seq_b skipped 1/13 features
seq_c skipped 3/11 features
```

这意味着若不处理，若干序列字段的所有 ID 信息会被完整丢弃。

### 6.2 最终配置

```bash
--use_hashed_seq_emb
--seq_hash_bucket_size 262144
```

### 6.3 具体实现

涉及文件：

```text
train.py
model.py
infer/model.py
infer/infer.py
run.sh
```

仅对原本因 `emb_skip_threshold` 被跳过的高基数 sequence 字段创建固定大小 hash embedding：

```python
if use_hashed_seq_emb and vs_int > emb_skip_threshold:
    emb = nn.Embedding(seq_hash_bucket_size + 1, emb_dim, padding_idx=0)
```

前向时进行 ID 映射：

```python
ids = torch.where(
    ids > 0,
    torch.remainder(ids, bucket) + 1,
    torch.zeros_like(ids),
)
e = emb(ids)
```

映射含义：

```text
padding / missing: 0 -> 0
有效原始 id: id -> id % 262144 + 1
```

普通、不超过阈值的 sequence 字段仍使用原本的完整 embedding，不受影响。

### 6.4 为什么这是低风险增强

该改动不会改变：

```text
sequence 长度
token 数量
attention 结构
time feature 结构
user/item cross 结构
```

它只把原先的：

```text
高基数 sequence 字段 -> 全零向量
```

替换为：

```text
高基数 sequence 字段 -> 内存可控的 hash embedding
```

### 6.5 效果与原因

实验反馈：

```text
效果还行，最后保留。
```

正向原因：

1. 它恢复了 baseline 原本完全丢失的序列字段信号。
2. Hash collision 自带一定正则，比建立完整超大 embedding 更节省参数、更不易直接记忆长尾 ID。
3. 只补充缺失信息，不与时间模块、dropout 或 item residual cross 重复建模。

需要特别区分：

```text
seq hash embedding 有正向反馈；
OOV single bucket 和 hashed OOV bucket 都未获得正向反馈。
```

原因是前者恢复的是“整个高基数字段原来被置零”的信息，而后者只是在超 vocab 样本上重新拆分未知值，两者作用对象不同。

## 7. 有效组合的整体理解

最终保留的改动可以按作用拆分为四层：

| 层次 | 保留改动 | 补充的能力 |
| --- | --- | --- |
| 行为语义 | 时间特征增强 | 行为新鲜度与周期规律 |
| 泛化能力 | Token dropout | 降低对单一强 token 的过拟合 |
| 匹配表达 | Item residual cross MLP | 轻量 user-item 条件交叉 |
| 信息完整性 | Skipped seq hash embedding | 恢复原本被零化的高基数字段 |

这几项能够组合的原因是职责相对独立：

```text
时间特征补充“什么时候发生”
hash embedding 补充“发生在什么高基数对象上”
item cross 补充“当前用户与物品如何匹配”
dropout 控制上述强信号的过拟合风险
```

相比之下，许多掉分尝试是在同一路径上重复叠加强表达能力，例如连续增加 target-aware pooling、DIN、attention bias 和额外 head，容易让模型变复杂但没有获得新增信息。

## 8. 无效或掉分消融汇总

### 8.1 时间方向

| 改动 | 目的 | 结果 | 可能原因 |
| --- | --- | --- | --- |
| RoPE | 加相对位置信息 | 不好，移除 | 真实时间差比位置更重要，与时间输入不匹配 |
| Time Attention Bias | 在 attention score 加时间偏置 | 不好，移除 | embedding 已有时间信号，形成重复约束 |
| Multi-Window Time Summary | 汇总 1h/1d/7d 兴趣 | 不好，移除 | 粗 pooling 混入弱相关历史 |
| `time_feature_mode=recency` | 仅保留 recency | 不好 | 去掉周期信息后表达不足 |
| Split / Domain Time Adapter | 不同 domain 单独修正时间表达 | 一般或不好 | 增加自由度，但没有引入新的可靠信息 |
| Meta 时间加入 user 侧 | 使用当前样本发生时刻 | 不好 | 与 sequence 时间周期信息重复 |

### 8.2 序列与 Query 方向

| 改动 | 目的 | 结果 | 可能原因 |
| --- | --- | --- | --- |
| Target-Aware Sequence Pooling | 用当前 item 对历史加权 | 不好 | 与后续交互重复，过早注入 item 噪声 |
| DIN residual / DIN query residual | 显式做兴趣激活 | 不好 | 在已有 HyFormer/query 交互上重复建模 |
| Multi-domain merged sequence branch | 合并各行为域建模 | 不好 | 不同域语义和时间尺度被混合 |
| Recent Query Pool / Recent Item Cross | 加强最近窗口 | 不好 | 当前窗口已保留近期强信号，继续增强易过拟合 |
| Full Seq Pool | 用全量历史生成 query | 无提升 | 长历史噪声进入 query，后续 block 又看不到完整历史 |
| Time-Aware History Sampling | 用远历史替换部分最近行为 | 无提升 | 损失了最重要的近期兴趣信号 |

### 8.3 特征、冷启动与输出结构方向

| 改动 | 目的 | 结果 | 可能原因 |
| --- | --- | --- | --- |
| Dense Log Norm | 压缩大尺度 dense 特征 | 无提升 | Linear + LayerNorm 已具备归一化能力，额外变换破坏语义 |
| User Pair Dense | 显式处理 user int/dense 对齐特征 | 不好 | 与已有 user 表达重复，fid 对齐不等于有效交叉 |
| Item Frequency Residual | 增加热度/冷启动信号 | 略掉分 | 热度已隐含于 ID 与行为，额外统计有偏差 |
| Item ID Dropout | 提升冷启动泛化 | 不好 | 直接丢掉当前任务中的强匹配信号 |
| OOV 单独 Bucket | 区分未知值与 padding | 很差 | 单一未知向量不稳定，训练/测试 OOV 分布可能不同 |
| Hashed OOV Bucket | 为 OOV 保留部分区分 | 不好，回退 | OOV 信号本身不稳定；不同于恢复整列被 skip 的 seq 字段 |
| Item Cross Attention | 加强 user-item 交互 | 不好 | 表达过强，较 MLP 更容易过拟合 |
| Item Residual Gate | 控制 cross residual 强度 | 不好，回退 | 为已有有效路径增加了不必要的自由度 |
| DCN / CrossNet Head | 输出前增加显式交叉 | 不好 | 主干已经做足够交叉，head 重复拟合 |

## 9. 赛后经验总结

### 9.1 真正有效的是补缺失信号，而非重复强化已有信号

正向改动中：

```text
真实时间特征：补充了原有位置表达不具备的时间语义
seq hash embedding：补回被直接置零的字段信息
item MLP cross：用轻量方式补充直接匹配路径
token dropout：为强信号提供约束
```

掉分改动中，很多是继续增强已经存在的交互或 pooling，信息增量不足而复杂度变大。

### 9.2 近期行为在该任务中非常重要

所有可能稀释或替换最近行为的方案均没有表现出收益：

```text
full sequence mean pooling
历史均匀/时间感知采样
粗粒度 multi-window summary
```

这说明当前数据下近期兴趣比泛化的长期画像更直接。

### 9.3 高基数信息不能简单全部丢弃，也不能无限记忆

`seq hash embedding` 的正向反馈说明：

```text
将超高基数 sequence 字段完全置零过于激进；
使用有限 hash bucket 恢复信息，是内存和效果之间更合适的折中。
```

但 OOV hash 失败说明，不是所有长尾映射都应被扩展；是否有效取决于该信号原先是否被系统性丢失，以及其训练/推理分布是否稳定。

### 9.4 训练与推理必须成对同步

凡是影响输入映射或参数形状的改动，都必须同时修改：

```text
train.py / model.py / dataset.py
infer/infer.py / infer/model.py / infer/dataset.py
```

本项目通过 `train_config.json` 将模型结构开关交给推理侧读取。对于 `seq hash embedding`，推理必须拿到：

```text
use_hashed_seq_emb
seq_hash_bucket_size
emb_skip_threshold
```

否则无法按同样结构恢复 checkpoint。

## 10. 最终结论

本次优化最值得保留的路线是：

```text
RankMixer NS tokenizer
+ 真实时间特征：bucket + log delta + Fourier + context gate
+ NS / sequence token dropout
+ item residual cross MLP
+ skipped sequence hash embedding
```

与其继续在 baseline 上叠复杂 attention、额外 pooling 或输出 head，更有效的方向是：

```text
识别 baseline 中被丢失或表达不足的信息，
用结构变化小、可控、能与主干互补的方式补回来。
```
