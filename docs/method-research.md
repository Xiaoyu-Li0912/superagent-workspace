# 模型自主方法检索（Method Research）

> 2026-11-27。回答"为什么不能让 agent 主动探索不同方案、并且用上联网"。

## 一、为什么之前没做到

对两个 frozen run 的实测（详见 `case-study-2026-11-27.md` §5.6）：

| 现象 | 数据 |
|---|---|
| 5 个分支草稿的代码相似度 | 0.26–0.28（代码不同） |
| 但方法族分布 | coupon：GBDT 98%/线性 62%/神经 53%；headlines：线性 100%/GBDT 91%/神经 38% |
| 纯神经 / SVM / KNN 候选 | **0 个** |
| 分支指令 | **完全相同**（`draft_agent.run` 对所有分支用同一段 prompt） |
| 74 步里 best 更新次数 | coupon 6 次、headlines 8 次 |
| 全程提升 | +2.22pp / +2.34pp |

结论：**系统探索的是同一套配方的变体，不是不同策略**。而且 headlines 那个看似有创意的"反称 Siamese"设计，在**第一个草稿的评审日志里就已出现**——它是模型先验，不是搜索发现的。

根因：prompt 里写了"必须新颖、必须不同"，但**agent 没有任何手段去了解有哪些可选方法**，只能凭先验重复同一套。

## 二、被否的"知识库"与本方案的区别

| | 被否的知识库 | 本方案 |
|---|---|---|
| 知识来源 | 预先整理好的静态领域经验 | 模型运行时自己联网查 |
| 注入时机 | 无条件插进每次调用 | 只在模型主动要求时注入一次 |
| 内容 | 领域答案/经验 | 通用方法的实现仓库名与描述 |
| 与论文 §3.3 的关系 | 静态 KB | "在每次规划决策之前检索"，正是论文描述的动态检索 |

老师原话允许"agent 能联网上网搜代码"。**红线是"不预先注入固定的领域经验"，不是"不许联网"。**

## 三、机制

```
模型（draft/improve/planning）
   │  在回答开头写一行： RESEARCH METHOD: <通用方法>, <通用方法>
   ▼
base_coder.plan_and_code_query
   │  解析请求 → CourseIntegration.method_research(phrases, modality)
   ▼
MethodResearcher（监督进程，候选沙箱仍禁网）
   │  ① sanitize：拒绝任务/数据集身份词
   │  ② GitHub 仓库搜索（主）→ Stack Exchange（备）
   ▼
把不可信的参考仓注入 prompt，模型重新规划并写代码（最多 1 轮）
```

### 硬护栏（可直接检查）

1. **查询只能由模型的通用方法词构成**。落在 `_GENERIC_ML` 白名单之外、且出现在任务描述里的词（如 `coupon`、`expiration`、`headline`）**一律拒绝**。
2. **含数字的 token 全部剔除**（数据集名/版本/文件名几乎都带数字）。
3. **最多 4 个方法词**；单个词必须是有意义的方法名（`xgboost` 可以，`prediction` 不行）。
4. **检索结果标注 UNVERIFIED**，并要求模型自行判断，不得照抄。
5. 全部在**监督进程**执行，候选仍 bubblewrap 禁网。
6. 每次最多 1 轮检索，无结果或拒绝时**不重试、不死循环**，直接用原回答。

### 实测（2026-11-27）

护栏：

| 输入 | 结果 |
|---|---|
| `gradient boosting` / `logistic regression` / `siamese network` / `text classification` / `stacking ensemble` / `categorical encoding` | ✅ 通过 |
| `coupon acceptance prediction` | 🚫 拒绝 `coupon`,`acceptance` |
| `in vehicle coupon recommendation` | 🚫 拒绝 `coupon` |
| `temperature time expiration` | 🚫 拒绝 |
| `headline click through rate`（在 coupon 任务上） | 🚫 拒绝（跨任务也不放行） |
| `prediction` / `time`（单词太泛） | 🚫 拒绝 |

检索质量（hit_rate 1.0）：

| 请求 | 返回 |
|---|---|
| `siamese network` | `adambielski/siamese-triplet` ★3175、`dhwajraj/deep-siamese-text-similarity` ★1412 |
| `text classification` | `facebookresearch/fastText` ★26500 |
| `stacking ensemble` | `h2oai/h2o-3` ★7532、`reiinakano/xcessiv` ★1263 |
| `gradient boosting` | `dmlc/xgboost` ★29018、`lightgbm-org/LightGBM` ★19019、`catboost/catboost` ★9220 |

**检索源的选择有实测依据**：Stack Overflow 适合报错（现有 `ErrorResearcher`），不适合"选方法"——同一个 `siamese network` 查询返回的是 chi2 特征选择问题。GitHub 仓库搜索的命中质量明显更高，因此作为主源，SE 仅作兜底。

GitHub 未认证搜索接口限 ~10 次/分钟，已加 6.5 秒间隔与 403/429 冷却退避。

## 四、成本与开关

```yaml
method_research_enabled: true      # 总开关
method_research_max_searches: 40   # 每 run 检索上限
```

- **只在模型主动写 `RESEARCH METHOD:` 时多花一次模型调用**；不写则完全零额外成本（已有测试保证）。
- 检索本身是 HTTP 请求，**不计模型费用**。
- 统计写入 `run/method_research.json`，含被拒绝的查询，便于合规审计。

## 五、与"组合 + 探索"的关系

本机制解决"**想到不同方案**"。方案之间的**组合与探索**仍由上游负责，不动其算法：
- 分支并行（`parallel_search_num`）
- Evolution（停滞、平台期） / Fusion（跨分支）
- 全局记忆的正负样本检索

剩余可选项（需另行确认，属上游算法改动）：
- **B. 多样性选择压力**：选择节点时惩罚与当前 best 结构过于相似的候选
- **C. 停滞时强制换族**：平台期后强制子节点使用不同方法族

## 七、冷启动方法族发现（2026-11-27 v2，主力机制）

### 7.1 为什么这才是关键（实测证据）

| | 首轮草稿分散度 | 全程搜索提升 | 比值 |
|---|---|---|---|
| coupon | 0.74pp | 1.48pp | 0.5x |
| **headlines** | **10.11pp** | **2.34pp** | **4.3x** |

headlines 首轮五个草稿：`失败 / 68.51 / 63.51 / 58.40`（另两个失败）。最差 58.40%、最好 68.51%，相差 10.11pp；而整个搜索跑 74 步只从 68.51% 爬到 70.85%（+2.34pp）。

**结论：起点决定上限，搜索只在起点的局部做微调。** 之前所有分支都写同一套 Kaggle 配方，一旦先验给了坏方案，74 步也救不回来。缺的不是边际收益，是**对不同方法族的充足尝试**。

### 7.2 流程：检索只发生在两个时点

```
一次 run 开始时：
  ① 模型提出 N 个方法族（N = 并行分支数）
       ↓ 每个族给出 name / search_terms / why
  ② 【检索时点 1】对每个提出的族强制联网检索（概念级）
       ↓ GitHub 仓库为主，Stack Exchange 兜底
  ③ 每个分支用占用表领取一个族（保证不重复）
       ↓
  ④ 【检索时点 2】该分支第一次把族转成具体算法时，再检索一次（实现级）
       ↓ 查询带上 "python implementation"，关注 API/数据形状/坑
  ⑤ 写代码 → 草稿产出
       ↓
  ⑥ 原有树搜索完全接管：Progressive MCGS / Evolution / Fusion /
     Aggregation / Global Memory / Stagnation / Top-K，一行未改
```

**除这两个时点外，任何地方都不检索**：没有报错驱动检索，没有循环内刷新，没有每步重查。这与论文 §3.3 的 retrospective memory 同形——**在规划决策之前检索，而不是持续检索**。理由：一旦探索空间已由方法族确定，后续再注入外部信息会让树搜索被外部内容牵引，破坏"分支各自独立探索"的前提。

### 7.3 已移除的检索（2026-11-27）

| 机制 | 状态 | 原因 |
|---|---|---|
| 报错驱动检索（`ErrorResearcher`） | **已删除** | 崩溃时的 traceback 检索会引入第三个时点，超出范围 |
| `RESEARCH METHOD:` 可选请求 | **已删除** | 探索不该是选择题；且实测模型从不使用 |
| 循环内/每步刷新 | **从未实现** | — |

`MethodResearcher.research()` 与 `sanitize()` 已随之一并删除（无调用者）。

### 7.4 论文机制完好性（逐项核对）

| 机制 | config 开关 | 状态 |
|---|---|---|
| Progressive MCGS (UCT) | `progressive_widening` / `exploration_weight` | ✅ |
| Multi-Mode Codegen — stepwise | `use_stepwise_generation: True` | ✅ |
| Multi-Mode Codegen — diff | `use_diff_mode: True` | ✅ |
| Intra-branch Evolution | `use_evolution: True` | ✅ |
| Cross-branch Fusion | `use_fusion: True` | ✅ |
| Multi-branch Aggregation | `use_aggregation: True` | ✅ |
| Global Memory | `use_global_memory: True` | ✅ |
| Stagnation detection | `use_stagnation_detection: True` | ✅ |
| Parallel search (3 分支) | `parallel_search_num: 3` | ✅ |
| Top-K / elitism | `min_exploration_weight` | ✅ |

**没有被削减的机制**：以上全部保持上游原状，我只在冷启动入口增加了方法族提议与两次检索。

### 7.5 为什么必须让模型自己提议，而不是硬编码

v1 曾硬编码 5 个族（GBDT/线性/神经/实例/概率），已删除。原因：

1. 这等于把"哪些方法值得试"的判断又交回给写代码的人，而这正是本项目**不允许**预先注入的东西；
2. 两个课程任务毫不相干（表格分类 vs 文本配对），固定列表对其中一个必然是错的；
3. 模型提议的质量实测更高——见 §7.6。

### 7.6 实测：模型提议的方法族

headlines 任务，3 分支，真实模型输出：

| 方法族 | search_terms | 检索命中 |
|---|---|---|
| Gradient boosted pairwise ranking | learning to rank, pairwise ranking, LambdaMART | ✅ |
| Siamese text encoder comparator | siamese network, sentence embeddings, contrastive loss | ✅ `deep-siamese-text-similarity ★1412` |
| Bayesian Bradley-Terry preference model | Bradley-Terry, beta-binomial, hierarchical model | ✅ |

三个族是三种**不同机制**，不是调参变体，且都不是写代码的人（我）会想到的组合。

### 7.7 为什么 `search_terms` 是必需的

模型自造的族名通常是新词，在代码搜索引擎上零命中：

| 查询 | GitHub 命中 |
|---|---|
| `Antisymmetric Sparse Difference Linear Model` | **0** |
| `shared two tower clickability scorer` | **0** |
| `learning to rank pairwise` | ✅ `Unbiased_LambdaMart ★225` |
| `siamese network` | ✅ `siamese-triplet ★3175` |

所以 PROPOSAL_PROMPT 要求模型**同时**给出 `name`（思路标签）和 `search_terms`（真实库会用的通用技术词）。族名仍用于相关性把关。

### 7.8 护栏（唯一保留的一条）

**禁止任务/数据集身份进入查询**：与任务描述重叠、且不属于通用 ML 词汇的词（`coupon`、`headline`、`click-through`…）会被拒绝，并记入 `run/method_research.json` 供审计。

被拒绝的查询不影响流程，只是该族没有检索结果。已有测试覆盖（`test_refuses_dataset_identity_in_query` 等）。

### 7.9 分支独占（占用表）

`register_node` 在 draft 返回**之后**才递增 `next_branch_id`，而并行草稿在任何注册之前就生成了。直接用计数器会导致**所有分支拿到族 #0**（2026-11-27 16:12 smoke 实测：两个分支都是 `Antisymmetric Sparse Difference Linear Model`）。

现在用 `_coldstart_claimed` 占用表：每次分配领取一个未被占用的族，全部占满后才回绕。

### 7.10 计费

| 项 | 计费 |
|---|---|
| 方法族提议 | **1 次模型调用**（每 run 一次，缓存在 agent，后续分支不重复） |
| 检索时点 1（每族一次） | HTTP，**不计模型费** |
| 检索时点 2（每分支一次） | HTTP，**不计模型费** |
| 分支写代码 | 正常模型调用 |


## 八、已知限制

- 只在 `base_coder`（单次 plan+code）路径生效；`stepwise`/`diff` 生成路径未接入，需在相应 prompt 中加同一段说明。
- 检索结果质量取决于 GitHub 搜索，可能混入不相关仓库（实测 `text classification` 曾返回 `pdf-inspector`）。
- 未认证配额在高频使用时会触发冷却，此时退回 Stack Exchange，质量下降。
