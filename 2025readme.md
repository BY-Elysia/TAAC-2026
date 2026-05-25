# 2025 广推比赛代码梳理

本文分析 `D:\广推\2025` 下两套主要代码：

- `baseline/`：官方 baseline 或基准版本目录，包含数据样例、训练、推理、模型和 RQ-VAE 代码。
- `develop/`：在 baseline 思路上继续优化后的版本，主要改动集中在数据管线、模型结构、训练 loss、混合精度和召回检索。

说明：以下结论按当前目录中的代码现状整理。当前 `baseline/` 已经不完全像“最原始官方极简版”，其中也能看到 HSTU-lite、TimeGate、in-batch InfoNCE 等改造痕迹；因此本文把它作为“基准版本现状”分析。

## 1. 数据部分

### 1.1 数据文件组织

`baseline/TencentGR_1k/` 中的数据主要由以下文件组成：

| 文件 | 作用 |
|---|---|
| `seq.jsonl` | 用户行为序列，每行是一个用户样本 |
| `seq_offsets.pkl` | 每个用户样本在 `seq.jsonl` 中的文件 offset，用于 seek 快速读取 |
| `indexer.pkl` | 原始 `user_id`、`creative_id`、特征值到 re-id 的映射 |
| `item_feat_dict.json` | 训练集中所有 item 的特征字典，主要用于负采样和候选 item 特征补全 |
| `creative_emb/` | 多模态 item embedding，包含 `81` 到 `86` 等不同维度的向量 |

`seq.jsonl` 每条 record 的格式是：

```text
[user_id, item_id, user_feature, item_feature, action_type, timestamp]
```

其中：

- `user profile` record：`item_id / item_feature / action_type` 为空。
- `item interaction` record：`user_feature` 为空。
- `user_id`、`item_id`、各类 sparse feature value 都已经过 re-id。
- `timestamp` 用于构造相邻 item 的时间间隔特征。

### 1.2 特征分组

数据集类里把特征分成几类：

| 类型 | 特征 |
|---|---|
| user sparse | `103, 104, 105, 109` |
| user array | `106, 107, 108, 110` |
| item sparse | `100, 101, 102, 111, 112, 114, 115, 116, 117, 118, 119, 120, 121, 122` |
| item array | 当前为空 |
| continual | 当前 user/item 都为空 |
| item emb | 由 `--mm_emb_id` 控制，默认 `81` |

多模态 embedding 维度在代码里写为：

```python
{"81": 32, "82": 1024, "83": 3584, "84": 4096, "85": 3584, "86": 3584}
```

需要注意：目录里存在 `emb_85_4096`，但代码把 `85` 写成 `3584`。默认只启用 `81`，所以不会触发；如果后续打开 `--mm_emb_id 85`，需要先核对并修正该维度，否则会读不到对应多模态文件。

### 1.3 baseline 的样本构造

`baseline/dataset.py` 的核心逻辑：

1. 通过 `seq_offsets.pkl` 对 `seq.jsonl` 做按用户随机读取，避免一次性加载全量序列。
2. 把 user profile 插到序列头部，把 item interaction 按时间顺序追加。
3. 从右往左截取最近 `maxlen + 1` 个 token，默认 `maxlen=101`。
4. 为每个位置构造：
   - `seq`：当前 token id
   - `pos`：下一跳正样本 item id
   - `token_type`：当前 token 类型，`1=item, 2=user`
   - `next_token_type`
   - `next_action_type`
   - `seq_feat`
   - `pos_feat`
   - `time_diff`
5. `time_diff` 是相邻 item 间隔的 log bucket，包含 day/hour/minute 三个维度。
6. `collate_fn` 会把 list-of-dict 特征尽量合并成 dict-of-tensors，供模型批量处理。

baseline 当前没有显式返回随机负样本，而是训练时用 batch 内正样本构造负库，并做 false negative mask。

### 1.4 develop 的数据改动

`develop/dataset.py` 相比 baseline 的主要变化：

- `__getitem__` 中显式生成 `neg` 和 `neg_feat`。
- 负样本来自 `item_feat_dict.json`，并避开当前用户历史 item。
- 在单样本阶段就把 `seq_feat / pos_feat / neg_feat` 转成 tensor dict，减少训练时反复解析 Python dict 的开销。
- `collate_fn` 合并多个样本的 tensor dict，遇到 array feature 长度不一致时做 padding。
- 推理集仍然处理 cold-start：测试集中没见过的 string feature value 会映射成 `0`。

这套改法的本质是：把“正样本 + 显式随机负样本 + 时间差 + tensor 化特征”提前到 Dataset 层，给后面的 InfoNCE 训练和混合精度训练铺路。

## 2. baseline 模型部分

### 2.1 模型输入

模型输入包含：

- 用户/item re-id embedding。
- user sparse / array feature embedding。
- item sparse / array feature embedding。
- item 多模态 embedding，经 `Linear` 投影到 hidden 维。
- token type mask，用来区分 user token 和 item token。
- `time_diff`，用于时间建模。

baseline 默认超参：

```text
batch_size=128
maxlen=101
hidden_units=64
num_blocks=2
num_heads=2
num_epochs=5
dropout_rate=0.2
mm_emb_id=81
```

### 2.2 特征融合

`BaselineModel.feat2emb` 逻辑：

1. item token 使用 `item_emb`，user token 使用 `user_emb`。
2. 各类 sparse/array/multimodal 特征分别 embedding 或投影。
3. item 侧特征 concat 后经过 `itemdnn`。
4. user 侧特征 concat 后经过 `userdnn`。
5. 序列 token 中 user 表示和 item 表示相加，作为后续序列模型输入。

baseline 的 `itemdnn/userdnn` 是单层 Linear 后接 ReLU，整体比较轻。

### 2.3 序列编码：HSTU-lite + TimeGate

baseline 已经不是普通 SASRec，而是一个 HSTU-lite 风格结构：

- 使用 `FlashMultiHeadAttention`，优先走 PyTorch `scaled_dot_product_attention`。
- 每层包含 attention 分支和 MLP 分支。
- 使用 `GatedFusion` 融合 attention 输出和 FFN 输出。
- 使用 LayerScale 小权重残差初始化。
- 保留绝对位置 embedding：`pos_emb`。
- 使用 `TimeGate`：把 `[day_bucket, hour_bucket, minute_bucket]` 映射成逐通道 gate，只在 item token 上缩放序列 embedding。

简单理解：

```text
特征 embedding
-> 加绝对位置编码
-> TimeGate 调整 item token
-> 多层 HSTU-lite block
-> LayerNorm
-> 最后一个位置作为用户向量
```

### 2.4 baseline 训练目标

baseline 的训练目标是 in-batch InfoNCE：

1. 模型输出序列位置向量 `seq_embs` 和正样本 item 向量 `pos_embs`。
2. 有效位置由 `next_token_type == item` 决定。
3. batch 内有效位置的正样本向量组成负样本库。
4. 对负样本库做 false negative mask：
   - 屏蔽与当前位置正样本相同的 item。
   - 屏蔽用户历史中出现过的 item。
   - 屏蔽 padding。
5. 用 cross entropy 让第 0 列正样本得分最高。

baseline 的优点是避免了逐样本随机负采样质量低的问题；缺点是训练稳定性和显存会受 batch 内有效位置数影响。

### 2.5 baseline 推理

baseline 推理流程：

1. `MyTestDataset` 读取 `predict_seq.jsonl` 和 `predict_seq_offsets.pkl`。
2. `model.predict` 生成用户 query embedding。
3. 读取 `predict_set.jsonl` 生成候选 item embedding。
4. 保存：
   - `query.fbin`
   - `embedding.fbin`
   - `id.u64bin`
5. 调用 `/workspace/faiss-based-ann/faiss_demo` 做 top-10 召回。
6. 把 retrieval id 映射回 creative id。

baseline 推理里会对 query/item embedding 做 L2 normalize，然后使用 inner product 检索，相当于 cosine similarity。

## 3. develop 优化改进

### 3.1 数据管线优化

develop 增加显式负采样：

```text
seq, pos, neg, token_type, next_token_type, next_action_type,
seq_feat, pos_feat, neg_feat, time_diff
```

这使训练时可以用“自己的正样本 + batch 内所有 neg”构造 InfoNCE，而不是拿其他样本的 pos 当负样本。这样能降低 false negative 风险，尤其推荐任务中不同用户可能喜欢同一 item，用别人的 pos 当负样本容易误伤。

同时 develop 把特征 tensor 化提前到 Dataset，减少模型前向里的 Python 循环和动态类型判断。

### 3.2 模型容量提升

develop 默认训练超参明显放大：

| 参数 | baseline | develop |
|---|---:|---:|
| hidden_units | 64 | 256 |
| emb_dim | 无独立参数 | 128 |
| num_blocks | 2 | 8 |
| num_heads | 2 | 16 |
| num_epochs | 5 | 12 |
| emb_dropout | 无 | 0.15 |
| attn_dropout | 无 | 0.0 |
| ffn_dropout | 无 | 0.0 |

同时 develop 把 id/sparse embedding 维度和 hidden 维解耦：

```text
embedding dim = 128
hidden dim = 256
```

这样可以控制 embedding 表参数量，同时提升序列编码器容量。

### 3.3 位置编码从绝对位置改为 RoPE

develop 移除了 `pos_emb`，改在 attention 层对 Q/K 应用 RoPE：

```text
Q, K -> RMSNorm -> RoPE -> attention
```

这样位置信息只进入注意力计算，不再直接加到 token embedding 上。理论收益是相对位置建模更自然，也减少内容特征和位置特征的简单相加干扰。

### 3.4 时间建模从 TimeGate 改为 attention 内偏置

baseline 的时间信息是先作用在序列 embedding 上：

```text
seq_embedding *= TimeGate(time_diff)
```

develop 改成在 attention 内把时间投影加到 K/V：

```text
time_diff -> Linear -> time_bias_k -> K + bias
time_diff -> Linear -> time_bias_v -> V + bias
```

这个改动让时间信息直接影响：

- Q-K 匹配分数。
- attention 对 V 的聚合结果。

相比在输入 embedding 上整体缩放，它更接近“时间影响注意力关系”的建模方式。

### 3.5 LayerNorm 改为 RMSNorm

develop 增加自定义 `RMSNorm`，用于：

- Q/K 归一化。
- attention layernorm。
- forward layernorm。
- user/item DNN 中间层。

RMSNorm 比 LayerNorm 少了均值中心化，计算更轻，也常用于大模型稳定训练。

### 3.6 HSTU attention 更彻底

develop 的 `FlashMultiHeadAttention` 改为一次 Linear 同时生成 `U, V, Q, K`，再用 SiLU 激活，并在 attention 输出后与 `U` 做 element-wise gate：

```text
projection(x) -> U, V, Q, K
attention(Q, K, V)
attention_output * U
out_linear
```

这比 baseline 中普通 Q/K/V 分离投影 + 外层 MLP/GatedFusion 更贴近 HSTU 的门控聚合结构。

### 3.7 user/item DNN 加深

baseline：

```text
concat features -> Linear -> ReLU
```

develop：

```text
concat features
-> Linear -> RMSNorm -> SiLU
-> Linear -> RMSNorm -> SiLU
```

这让非序列特征和 item 多模态特征的融合能力更强。

### 3.8 训练 loss 改动

develop 训练时：

1. 模型直接返回归一化后的 `seq_embs / pos_embs / neg_embs`。
2. 正样本是当前位置真实 next item。
3. 负样本是 batch 内所有显式采样的 `neg`。
4. temperature 固定为 `0.03`。
5. 点击样本 `action_type=1` 的 loss 权重设为 `3.0`。
6. 使用 `autocast + GradScaler` 做混合精度。
7. 增加梯度裁剪 `clip_grad_norm_=1.0`。
8. 日志增加 positive similarity、negative similarity、点击样本 HitRate@10。

这部分优化的核心是：

- 用点击样本加权，让训练更关注高价值行为。
- 用显式负样本减少 false negative。
- 用 AMP 和梯度裁剪提升速度与稳定性。

### 3.9 推理和 ANN 改动

develop 新增 `torch_ann.py`，用 PyTorch 实现 top-k 检索，替代外部 FAISS demo：

- 支持 inner product。
- 支持 cosine similarity。
- 支持 query batch 处理，避免一次性矩阵太大。
- 输出格式仍保持 `id100.u64bin`。

`develop/infer.py` 里直接调用：

```python
torch_ann_search(..., top_k=10, metric_type=0, batch_size=512)
```

这使推理不再依赖 `/workspace/faiss-based-ann/faiss_demo`，在本地调试会方便很多。

不过需要注意：这是暴力矩阵乘 top-k，不是真正索引型 ANN。候选集很大时速度和显存压力会明显高于 HNSW/FAISS。

## 4. baseline 与 develop 对比总结

| 模块 | baseline | develop |
|---|---|---|
| 数据读取 | offset 随机读取 | 保留 |
| 正样本 | next item | 保留 |
| 负样本 | batch 内 pos 作为负库，带 false negative mask | Dataset 显式随机 neg，训练时用 batch 内 neg |
| 特征合并 | collate 动态合并，模型兼容 list/dict | Dataset 先 tensor 化，collate 合并 tensor dict |
| 位置编码 | 绝对位置 embedding | RoPE |
| 时间建模 | TimeGate 缩放 item token | time bias 加到 K/V |
| 归一化 | LayerNorm 为主 | RMSNorm + 最后 LayerNorm |
| 特征 DNN | 单层 Linear + ReLU | 双层 Linear + RMSNorm + SiLU |
| attention | SDPA + HSTU-lite block | U/V/Q/K 统一投影 + RoPE + time bias + gate |
| 训练 | Adam + InfoNCE | Adam + AMP + weighted InfoNCE + grad clipping |
| 行为权重 | 未使用 `next_action_type` | 点击样本 3 倍权重 |
| 监控 | train/valid loss | loss + pos/neg sim + HitRate@10 |
| 推理检索 | 外部 FAISS demo | PyTorch top-k 检索 |

## 5. 可以迁移到 2026 的经验

值得优先参考的点：

1. **特征 tensor 化提前到 Dataset/Collate**：减少模型 forward 里的 Python 循环。
2. **显式负采样 + batch 内 neg 扩展**：比直接拿其他用户正样本做负样本更稳。
3. **点击行为加权**：如果 2026 任务仍有曝光/点击/转化等行为差异，应优先把高价值行为写进 loss。
4. **AMP + 梯度裁剪**：对大模型训练很实用。
5. **query/item 归一化后内积检索**：训练与召回目标更一致。
6. **推理本地化**：`torch_ann.py` 适合小规模调试；正式大规模候选库仍建议用 FAISS/HNSW。

需要谨慎验证的点：

1. **RoPE 是否一定优于绝对位置**：develop 采用 RoPE，但是否增益需要以验证集/线上指标为准。
2. **time bias 加到 K/V 是否优于 TimeGate**：思路更精细，但也可能更敏感。
3. **模型容量放大**：hidden 256、8 层、16 头带来更强表达，也带来过拟合和训练成本。
4. **PyTorch 暴力 ANN**：方便但不适合超大候选库。
5. **多模态维度配置**：尤其检查 `85` 的维度和目录名不一致问题。

## 6. 关键代码索引

| 文件 | 重点 |
|---|---|
| `baseline/dataset.py` | 数据读取、特征补全、时间差 bucket、baseline 样本构造 |
| `baseline/model.py` | HSTU-lite、TimeGate、特征融合、in-batch InfoNCE 所需输出 |
| `baseline/main.py` | 训练入口、false negative mask、in-batch NCE |
| `baseline/infer.py` | query/item embedding 导出、FAISS demo 检索 |
| `baseline/model_rqvae.py` | RQ-VAE / residual quantization 相关代码，当前主训练链路未直接使用 |
| `develop/dataset.py` | 显式负采样、特征预 tensor 化、neg_feat |
| `develop/model.py` | RMSNorm、RoPE、time bias to K/V、HSTU gate、归一化输出 |
| `develop/main.py` | AMP、weighted InfoNCE、梯度裁剪、HitRate@10 监控 |
| `develop/infer.py` | develop 推理链路 |
| `develop/torch_ann.py` | PyTorch 版 top-k 检索 |
