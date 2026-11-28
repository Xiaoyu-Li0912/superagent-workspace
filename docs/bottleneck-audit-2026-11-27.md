# headlines 任务的瓶颈审计（2026-11-27）

> 全部为 train/val 实测。**未读取 test 标签**。

## 一、核心发现：瓶颈不在搜索，在候选能用的资源

### 1.1 探索本身没有问题——融合、进化、Top-K 都跑了

| 机制 | 触发次数 | 证据 |
|---|---|---|
| Evolution（停滞时进化） | **39 行**，至少 6 次实际执行 | `🔄 Using evolution for stagnant node ...` |
| Fusion（跨分支融合） | **1 次** | `🎯 Triggering fusion ... (after 6h)` |
| **Aggregation（根节点聚合）** | **0 次** | 日志中 `aggregat*` 零命中 |
| Top-K / elitism | 3 次 | `✅ Selected unexpanded Top-K node` |
| Patience（停滞计数） | 53 行 | 正常工作 |

**融合确实生效了**：`ca16a245e4` 节点融合了 8 个候选、5 个参考，产出 `8ce13535...`，但该节点分数 **0.6830 < 父节点 0.6894**（记忆库记录 `label=-1`）。**融合产生的是负收益**。

**聚合从未触发**——这是第一个真问题，见 §3。

### 1.2 最好的模型是什么

`645f9b7ac6ac4cd4b2890f4333b05a64`（0.7117），1545 行，标题写着
`Cross-encoder pair classifier — merged solution`：

```
PairTextPreprocessor ([CLS] A [SEP] B [SEP])
  → PairFeatureBuilder (antisymmetric f(A)-f(B))
  → CrossEncoderPairClassifier (joint self-attention + MLP head)   ← 从零训练
  → antisymmetric logits (logit(A,B)-logit(B,A))/2
```

**关键：`CrossEncoderPairClassifier` 是从零训练的自己的 transformer，没有预训练权重。**

### 1.3 实测上限：纯 TF-IDF 路线到 0.71 就到顶了

我在验证集上跑了完整的特征工程对照：

| 做法 | val acc | vs 基线 |
|---|---|---|
| 朴素拼接 `TF-IDF(A + [SEP] + B)` + LR | **0.5245** | +1.3pp ← 几乎无用 |
| `char_wb` 拼接 + LR | 0.5053 | −0.6pp |
| **word diff `f(A)−f(B)`** + LR | 0.6840 | +17.2pp |
| **char diff** + LR | 0.6968 | +18.5pp |
| **word diff + char diff** + LR | **0.7074** | +19.6pp |
| 加 swap 增广 | 0.7064 | +19.5pp |
| 加标量交互特征 | 0.6915 | +18.0pp |
| **我们的 v2 best** | **0.7117** | +20.0pp |

**结论 1**：这个任务的关键是**反称特征**（`f(A)−f(B)`），不是模型的复杂度。拼接式 TF-IDF 完全无效（52.4%），差分式立刻到 70%。

**结论 2**：**所有纯 TF-IDF 变体都卡在 0.71**。我们的 v2（0.7117）已经是这条路线的最好水平。要到 80% 必须换路线——需要**语义表示**。

### 1.4 语义表示被沙箱切断了

| 检查项 | 结果 |
|---|---|
| 系统里装了 `transformers` / `sentence_transformers` | ✅ 都装了 |
| 本地有预训练权重 | ✅ `~/.cache/huggingface/hub/models--BAAI--bge-base-en-v1.5` |
| **候选沙箱能否访问** | ❌ **不能** |

`src/superagent/runner.py` 的 bubblewrap 配置：

```python
"--unshare-all", "--clearenv",
"--ro-bind", "/usr", "/usr",
"--ro-bind", str(self.environment), str(self.environment),
"--ro-bind", "/etc/ld.so.cache", ...
# 没有任何 HOME 或 HF cache 的挂载
```

同时环境说明明确告诉候选：

> "**No network or pretrained candidate cache.**"

**这就是 80% 与 71% 的差距来源**：达到 80% 需要预训练语言模型（BERT/bge 微调或特征提取），而我们的候选**拿不到权重、也没有网络**，只能从零训练小 transformer 或做 TF-IDF。

## 二、逐次改动的性能对比

| 版本 | 日期 | 关键变化 | val | 变化 |
|---|---|---|---|---|
| full ① | 2026-11-18 | 基线 | 71.17% | — |
| full ② | 2026-11-19 | 无实质改动 | 70.85% | −0.32pp |
| **v2** | 2026-11-27 | 冷启动方法族（模型提议）+ 两时点检索 | **71.17%** | **+0.32pp** |

**三次运行都在 70.85–71.17% 之间，波动 ±0.32pp。** 这是同一个上限的三次采样。

## 三、集成确实没用——这是实测的

我在**同一沙箱**里用每个分支候选**各自的 `model/`** 重新预测验证集（关键：`superagent predict` 总是重载 `run/best`，所以之前三次都得 0.7117，那是同一个模型；必须直接用候选目录）：

| 分支 | 独立 val acc |
|---|---|
| `d017825642` (Pairwise GBDT) | **0.7085** |
| `eb9ce7972e` (Siamese Bradley-Terry) | 0.7000 |
| `fbe0a58f68` (Cross Encoder) | 0.6553 |

预测级集成结果：

| 组合 | acc |
|---|---|
| GBDT + Siamese | 0.7064 |
| GBDT + CrossEnc | 0.6851 |
| Siamese + CrossEnc | 0.6798 |
| 三者全投 | 0.7011 |
| **最好集成** | **0.7064** |
| **最好单分支** | **0.7085** |
| **集成增益** | **−0.21pp（负收益）** |

**所以"聚合没触发"不是损失，反而是幸运**——如果它跑了，结果会更差。

**原因**：三个分支的准确率是 0.7085 / 0.7000 / 0.6553，但它们**错的地方高度重叠**。CrossEncoder 明显更弱（0.6553），多数投票里它把 GBDT 的正确判断拉低了。

这解释了为什么 Fusion 那次也是负收益（0.6894 → 0.6830）：**异构方法族的集成 = 用弱模型投票拖累强模型**。

## 四、真正的瓶颈：预训练语义表示被沙箱切断

### 4.1 实测：纯 TF-IDF 路线在 0.71 就封顶

| 做法 | val acc |
|---|---|
| 朴素拼接 TF-IDF(A+[SEP]+B) | 0.5245 ← 几乎无用 |
| word diff f(A)−f(B) | 0.6840 |
| char diff | 0.6968 |
| **word+char diff** | **0.7074** |
| + swap 增广 | 0.7064 |
| + 标量交互 | 0.6915 |
| 我们的 v2 best | 0.7117 |

**所有变体都在 0.69–0.71 之间**。这已经是 TF-IDF 表达的极限。

### 4.2 候选拿不到预训练权重

| 检查 | 结果 |
|---|---|
| `transformers` / `sentence_transformers` 已安装 | ✅ |
| 本地有权重 `models--BAAI--bge-base-en-v1.5` | ✅ |
| 候选沙箱可访问 | ❌ **不可访问** |

`src/superagent/runner.py` 的 bwrap 只挂载 `/usr`、venv、`/etc/ld.so.cache`、代码、数据、model、output，**没有任何 HF cache 的挂载**。环境说明也明确写着：

> "**No network or pretrained candidate cache.**"

所以候选只能：① 从零训小 transformer（best 就是 1545 行的自定义 cross-encoder），或 ② 做 TF-IDF。**两条路都到不了 80%。**

### 4.3 这就是 9pp 差距的来源

达到接近 80% 需要**预训练语义表示**（如 bge/BERT 特征提取或微调）。这不是搜索算法的问题，是**能力边界的问题**。

## 五、逐次改动与性能差异

| 版本 | 日期 | 改动 | val | 变化 |
|---|---|---|---|---|
| full ① | 11-18 | 基线 | 71.17% | — |
| full ② | 11-19 | 无实质改动 | 70.85% | −0.32pp |
| **v2** | 11-27 | 冷启动方法族 + 两时点检索 | **71.17%** | +0.32pp |

三次全在 70.85–71.17%（±0.32pp）。**这是同一天花板的三次采样。**

机制层面 v2 确实更活跃（首轮分散度 0.1447 vs 0.1245，三族真实分叉），但**最优值没动**，因为天花板由特征表达决定，不由搜索决定。

## 六、问题清单与优先级

| # | 问题 | 影响 | 证据 |
|---|---|---|---|
| **1** | **候选无预训练权重/无网络** | **~9pp（决定性）** | bwrap 无 HF 挂载；环境说明明示 |
| 2 | Aggregation 从未触发 | 0（实测集成是负收益） | `aggregat*` 零命中；集成 −0.21pp |
| 3 | Fusion 只 1 次且负收益 | −0.64pp | 0.6894 → 0.6830，记忆标 `label=-1` |
| 4 | 融合窗口太晚（6h / 8h 窗口） | 机制空转 | 实际 `time=74.1%` |
| 5 | 预算 20 元只够 72 步 | 搜索深度受限 | 16.68 元 / 72 步 |

**只有 #1 能解释 9pp。** #2–#5 都是 1pp 量级或负收益。

## 七、建议（需要你决策）

### 首选：开放预训练权重给候选（唯一能触及 9pp 的改动）

```python
# runner.py 增加只读挂载
"--ro-bind", "/home/<user>/.cache/huggingface", "/hf-cache",
"--setenv", "HF_HOME", "/hf-cache",
"--setenv", "TRANSFORMERS_OFFLINE", "1",
```

并把环境说明改为"本地可用 bge-base-en-v1.5（只读，无网络）"。

**合规判断**：这是**预训练权重（工具）**，不是课程知识库（答案）。老师允许联网搜代码，本地权重同理。**但这改变了候选能力边界，需要明确授权。**

### 次选：修正融合策略

异构融合已证负收益。应改为：
- 只在**同族**分支间做代码 Fusion
- 跨族**不做**投票集成（实测有害）

### 不建议

延长搜索步数/预算。已验证搜索在 0.71 附近完全饱和，多跑只会重复采样。
