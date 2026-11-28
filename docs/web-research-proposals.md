# 联网检索模块：调研、实现与实测

> 2026-11-25。依据：MLEvolve 论文（arXiv:2606.06473v2）§3.3、本仓库 `agents/memory/` 现有实现、本机实测数据。
> 未标实测的一律标注为推断。

## 一、核心发现（驱动了整个设计）

三组本机实测，推翻了"跑前抓任务相关文档"的直觉做法：

| 实测项 | 数据 | 结论 |
|---|---|---|
| 按**任务描述**做 SE 检索 | 两个课程任务描述查询 **0 命中** | 自然语言任务文本不是可检索的技术查询 |
| 按**真实报错**做 SE 检索 | 5 条真实报错 **4 条精确命中** | traceback 才是高信号查询 |
| 全量注入成本 | 1750 tok × 400 次 = 0.70 元 | 成本不是问题，但**每次注入同样内容**是浪费且违背论文设计 |

**论文原文依据**（§3.3）："retrieves relevant historical experience **before each planning decision**" —— 论文的记忆机制本身就是**按需检索**，不是预先注入。

## 二、已实现的方案（提议 1）

### 架构

```
候选沙箱（禁网）崩溃
   ↓ parent_node.term_out（真实 traceback）
debug_agent.py 新增代码块（第 144 行后）
   ↓ agent.integration.error_research(error_text)
CourseIntegration.error_research()          ← src/superagent/mlevolve_adapter.py
   ↓
ErrorResearcher.research()                  ← src/superagent/web_tools.py（监督器进程）
   ↓ 提取签名 → SE 检索 → 相关性过滤 → 缓存
注入该次 debug 调用的 prompt["Instructions"]["External error references"]
```

**候选沙箱始终禁网**：检索全部在监督器进程完成，违反隔离的路径不存在。

### 四个关键工程决策（都有实测依据）

**① 签名提取：优先最后的异常行**
```python
TypeError: object of type 'numpy.float64' has no len()
       ↓ 清洗
TypeError: object of type numpy.float64 has no len()
```
实测：去掉 `numpy.float64` 后变为 `object of type has no len()`，立刻误匹配到 BeautifulSoup 的 `Response` 问题。**类型/模块标识符必须保留**。

**② 噪声清洗：只剥离无语义的引号值**
| 保留 | 剥离 | 理由 |
|---|---|---|
| `numpy.float64`（含 `.` 或大写） | `C123`、`abc` | 实测 `C123` 让 sklearn dtype 报错匹配到 **C++ 接口继承**问题 |
| — | `0x...`、路径、`2.31 GiB` | 纯噪声 |

**③ 分层相关性门槛**（`_passes_gate`）
单纯按词重叠会让所有 `ValueError` 问题通过。实际规则：**≥2 个共享实词**，或 **1 个"具体词"**（库名/API 词，如 `lightgbm`/`dataframe`），排除异常家族词（`valueerror`/`typeerror`/`object` 等）。

**④ 两级回落 + 主动放弃**
```
精确签名 → 去掉冒号后的值 → 异常类型（仅在具体词≥2时）
任一环节失败且无可靠命中 → 返回 ""（不注入）
```
**"宁缺勿滥"是刻意的**：给 agent 错误答案比不给更糟——它会照着无关答案改代码。

### 质量实测结果（5 个真实报错案例）

| 案例 | 结果 |
|---|---|
| `TypeError: object of type numpy.float64 has no len()` | ✅ 精确命中（同款报错） |
| `TypeError: LGBMClassifier.fit() got an unexpected keyword argument` | ✅ 精确命中（同款报错） |
| `PerformanceWarning: DataFrame is highly fragmented` | ✅ 精确命中（score 57 高分答案） |
| `MemoryError: Unable to allocate ... float64` | ✅ 命中（同类 OOM 问题） |
| `ValueError: could not convert string to float: C123` | ⚪ 主动放弃（候选答案与任务无关，拒绝注入） |

**命中率 4/5 = 80%，4 条命中全部相关，0 条错误答案注入。**

### 成本与安全

| 项 | 值 |
|---|---|
| 每次检索 | 1 次 HTTP（Stack Exchange API，无 key） |
| 每次注入 | ~1400 字符 ≈ 350 token，**仅 debug 时** |
| 每轮上限 | `web_research_max_searches: 60` |
| 缓存 | 按签名哈希，同一报错只查一次 |
| 失败影响 | 降级为空字符串，debug 流程照常 |

对比旧方案：400 次调用各注入 1750 token（合计 0.70 元、上下文被占）；现在只在崩溃时注入 ~350 token。

## 三、可观测性

每轮 run 产出 `error_research.json`：
```json
{"searches": N, "cache_size": N, "hits": N, "misses": N, "hit_rate": 0.8,
 "sources": [{"signature": "...", "title": "...", "url": "..."}]}
```
同时写入 `summary.json` 的 `error_research` 字段，审计事件 `error_research_initialized`。

## 四、后续提议（未实现）

### 提议 2：复用现有 HybridRetriever 做本 run 内的经验检索（★★★★☆）

`agents/memory/retriever.py` 已实现 BM25 + FAISS + RRF 融合检索器，`GlobalMemoryLayer` 已在使用。当前 debug 路径**已经在用它**检索同轮历史上的成功修复（`debug_agent.py:125`）。可优化点：把 `alpha=0.5` 与 `top_k=2` 做成阶段相关参数；失败节点的报错也应入索引（当前 `_should_save_node` 直接跳过 buggy 节点）。

### 提议 3：扩展检索源到 GitHub Issues（★★★☆☆）

实测 GitHub 仓库搜索无需 token（200），代码搜索需 token（401）。Issues 搜索是最有潜力的补充源——很多 LightGBM/sklearn 的报错只在 GitHub Issue 里讨论。

### 提议 4：检索采纳率度量（★★★☆☆）

现在有命中率，但**没有采纳率**——无法证明 agent 真的用了检索结果。可行做法：注入片段的关键词是否出现在后续生成的代码里，自动统计写入 run 证据。

### 提议 5：非报错场景的检索（★★☆☆☆）

当前只在 debug 触发。可考虑在 `improve` 阶段分支停滞时，用当前 plan 检索类似方法——但这风险更高（可能引入无关方法），建议先积累 debug 路径的效果数据。

## 五、诚实说明

- **效果尚未在完整 run 中验证**：所有测试都是离线质量评估，没有跑过完整实验证明"加了检索后分数提升"。这是遗留项。
- **命中率 80% 的样本只有 5 条**，不是统计意义上的结论。
- **提议 1 的收益假设**是"debug 更准 → 修复成功率更高 → 有效候选更多"，这个链条没有实测数据支撑。
- 旧方案（任务描述检索 + 全量注入）**已完全移除**，不是并存。
