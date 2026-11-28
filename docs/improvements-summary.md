# SuperAgent 改进总览（2026-11-17 ~ 11-19）

> 本文由 AI 协助整理，基于原始工作区（`superagent-workspace-main.zip`，2026-11-17 快照）与当前工作区的逐文件 diff 生成。
> 总量：**17 个文件，+488 / −75 行**；56 项离线测试全绿；全部改动已在 `LOCAL_CHANGES.md` / `journal.md` / `AGENTS.md` 留痕。

## 一、改动总表（按文件）

| 文件 | 行数 | 改动内容 |
|---|---|---|
| `src/superagent/llm_gateway.py` | +98/−33 | ① 空正文/schema 校验失败按 prompt 哈希记忆，**变体重试**（升温度+格式纠正提示，默认 2 次）；② 成功响应按精确 payload 哈希**本地缓存**，重复派发零计费返回；③ unknown 笔按团队核定估计值 0.18 元/笔入账；④ 新审计事件 `llm_dedup_hit`/`llm_content_rejected`/`llm_content_retry_scheduled` |
| `src/superagent/web_tools.py`（新增） | +212 | 监督器侧**联网检索**：抓取已安装库的官方文档正文（scikit-learn/LightGBM/CatBoost/PyTorch/pandas）与开源仓库信息，按任务描述关键词筛出相关段落，作为可选参考块注入 agent 提示。替代被教师裁决撤回的知识库 |
| `src/superagent/mlevolve_adapter.py` | +30/−6 | ① `CourseIntegration.web_research()` 与 `instructions()` 注入参考块；② `library_probe()` 探测候选实际可用库；③ `budget_progress()` 预算探针改为 **max(金额比例, 调用数比例)**；④ 噪声感知阈值注入（1σ=0.5/√n_val）；⑤ 知识库 exp_id 派生已撤回 |
| `src/superagent/budget.py` | +10/−2 | unknown 笔支持团队核定估计值入账（0.18 元/笔） |
| `src/superagent/orchestrator.py` | +22/−2 | 接线：`content_retry_attempts`/`unknown_estimate_rmb`/`n_val`/联网检索（含 `web_research_enabled` 开关，写 `web_research.json`） |
| `third_party/.../engine/conditions.py` | +41/−6 | 融合/聚合窗口：**原 6–10h 时间窗保留**，叠加预算比例通道（**仅下限 25%**）；**终局保证**（预算 ≥85% 强制开闸聚合）；`budget_fraction()` 探针 |
| `third_party/.../engine/agent_search.py` | +8/−1 | 分支融合的"时间过半"门槛并联预算比例判据 |
| `third_party/.../config/config.yaml` | +9/−0 | 两个新旋钮：`fusion_min_budget_fraction`（0.25）、`fusion_final_slice_fraction`（0.85） |
| `third_party/.../agents/prompts/validation_template_prompts.py` | +10/−2 | **P0.3 可执行性检查**：设计提案/伪代码/桩实现必须 needs_revision=True |
| `third_party/.../agents/result_parse_agent.py` | +1/−1 | metric schema 类型修正（number → number\|null），消除解析失败误杀 |
| `third_party/.../engine/coldstart/*.json` | **0（已恢复原版）** | 2026-11-19 教师裁决不得使用知识库，课程侧曾加的三类指引与 `course_*` 映射全部撤回 |
| `configs/runtime.yaml` | +9/−1 | unknown 政策（不限派发 + 0.18 元/笔）；新增 `web_research_enabled` / `web_research_timeout_seconds` |
| `AGENTS.md` / `journal.md` / `LOCAL_CHANGES.md` | +60/−22 | 政策与工作留痕同步 |
| `tests/test_mlevolve.py` / `test_runtime.py` | +150/−1 | 新增 14 个测试（联网工具解析/降级/注入/预算探针/终局保证/重试/缓存/阈值），总 59 项全绿 |
| `configs/runtime-smoke*.yaml`（新增） | — | 两份小额验证配置（调试用，与正式配置隔离） |

**明确未动**：搜索主逻辑、记忆、选择/回传、`runner.py` 沙箱、`model_policy.json`、任务 yaml、thinking 开关、最终 test（从未访问）。

## 二、论文依据映射（MLEvolve, arXiv:2606.06473, §4.3/4.4 消融）

| 我们的改动 | 对应论文机制 | 消融价值 | 修复前状态 |
|---|---|---|---|
| **监督器联网检索**（替代知识库；教师裁决不得加载 KB） | §3.3.1 Domain Knowledge Base 的**对外信息通道**（不改 KB 本体） | 参照 −22.2pp 量级 | KB 机制按裁决保持关闭；改为监督器抓官方文档/开源仓库并注入 |
| 融合/聚合的预算比例通道 + 终局保证 | §3.2.2 Cross-branch reference / Multi-branch aggregation | −11.1pp（跨分支引用） | 聚合/融合从未触发（预算内活不到 6–10h 窗口） |
| 精英引导的时间自然激活（unknown 政策使 run 活满窗口） | §3.2.2 Elite-Guided exploitation | −11.1pp | 时间 <70% 即死，从未进入 late 相 |
| 进化/平台期机制自然触发 | §3.2.2 Intra-branch Evolution | −33.4pp（全表最大） | 短 run 中机会稀少 |
| 变体重试 + 去重缓存 | §3.4.2 Adaptive Code Generation 的稳定性支撑 | — | 同签名重复派发 17 笔（0.21 元白付）、空正文 ×4 白付 |
| 预算探针纳入调用数比例 | 课程约束（400 次派发上限）而非论文机制 | — | 仅看金额时，跑满 400 次仍显示预算未耗尽，终局聚合不触发 |

## 三、运行证据（优惠券五轮 + headlines 两轮）

### 优惠券（正式配置 100 步/8h/400 次/20 元）

| 轮次 | 日期 | 版本 | accuracy | 候选(有效) | 步数 | 实付 | 停止原因 |
|---|---|---|---|---|---|---|---|
| R1 | 11-18 | 原版 | 74.63% | 11(5) | 11 | 2.04 | unknown×3 |
| R2 | 11-18 | +网关修复 | — | 0 | 0 | 0.48 | unknown×3 |
| R3 | 11-18 | +知识库/触发器 | 76.70% | 25(12) | 25 | 4.63 | unknown×3 |
| R4 | 11-19 | +噪声阈值/审查 | 76.55% | 9(7) | 9 | 1.96 | unknown×3 |
| **R5** | **11-19** | **+unknown 政策** | **77.93%** 🏆 | **77(52)** | **74** | **13.50** | **call_limit ✓** |

**关键拐点**：R5（unknown 不设限后）run 存活 7.75 小时，**论文的时间型机制（融合 6h 窗、精英 70% 相）首次自然激活**，分数创历史新高（超越早期 77.34% 纪录）。

### headlines（文本对模态）

| 轮次 | 日期 | accuracy | 候选(有效) | 步数 | 停止原因 |
|---|---|---|---|---|---|
| smoke | 11-18 | 69.36%（首稿） | 1(1) | 1 | 手动中止 |
| 完整① | 11-18 | 71.17% | 45(32) | 44 | unknown×3 |
| **完整②** | **11-19** | **70.85%** | **74(54)** | **73** | **call_limit ✓** |

（两次完整跑精度差 0.32pp，在验证集 1σ=1.63pp 噪声带内统计等价；新政策 run 的搜索量 +64%。）

## 四、机制激活证据（R5 日志原文摘录）

```
🎯 Triggering fusion for stagnant node ... (after 6h)        ← 融合首次触发
📊 Phase: late (>=70%), requesting Top-3 (max 2 per branch)  ← 精英首次激活
🔥 EVOLUTION PLATEAU DETECTED! ... Magnitude-Based prompt    ← 平台期检测反复触发
llm_dedup_hit / llm_content_retry_scheduled                  ← 网关新行为全程审计
```

## 五、2026-11-22 合规变更与缺失补强

### 5.1 知识库撤回（教师裁决）

**决定**：模型不得加载知识库。落地：`engine/coldstart/*.json` 恢复上游原版（课程侧曾加的 3 条 `course_*` 映射 + 9 条三类指引全部删除），`exp_id` 固定为无匹配值，机制保持原实现并始终返回无指导。门禁：`coldstart_guidance_found` 断言改为 `False`，新增"未知 id 无指引"测试。

### 5.2 替代方案：监督器联网检索

教师在撤回知识库的同时认可"agent 可以联网搜代码"。实现 `src/superagent/web_tools.py`：

| 维度 | 做法 |
|---|---|
| 在哪跑 | **监督器进程**，候选沙箱仍 bubblewrap 禁网（不放松隔离） |
| 抓什么 | 已安装库的官方文档正文（scikit-learn 集成/特征提取/交叉验证，LightGBM 参数与入门，CatBoost 示例，PyTorch，pandas 类别数据）+ GitHub 仓库搜索（star 排序） |
| 怎么筛 | 从任务描述抽通用关键词（剔除 predict/classify 等所有任务共有的泛动词，避免搜索引擎做词典匹配），只保留命中关键词的文档段落 |
| 怎么用 | 注入 agent 提示的"可选参考块"，明确要求**批判评估、改造而非照抄、对照真实数据验证** |
| 降级 | 任一来源失败 → 空结果，不影响运行；`web_research_enabled: false` 可完全离线 |
| 证据 | 每轮写 `runs/<name>/web_research.json`（queries/sources/text），审计事件 `web_research_done`/`_failed`/`_skipped` |

**为什么不用通用搜索引擎**：实测（2026-11-22）cn.bing.com 对技术查询返回词典页与中文小说、Stack Exchange API 对短查询近乎空，两者都不可靠；官方文档站与 GitHub API 稳定可达且天然切题，因此定为主源。这条取舍如实记录，不宣称"有搜索就一定有提升"。

### 5.3 检查中发现的缺失与已修

| 发现 | 影响 | 处理 |
|---|---|---|
| 预算探针只看金额比例，不看调用数 | 400 次派发上限先到时金额比例仍低，终局聚合（85%）永不触发 | 探针改为 `max(金额比例, 调用数比例)` |
| 预算窗口设了 0.95 上限 | 跑满 400 次时比例=1.0，窗口关闭，**恰好关掉它要服务的终局聚合** | 去掉上限，只保留 25% 下限 |
| 聚合/融合需要 ≥2 个成功分支 | 分支若全崩则分支材料不足 | 保留（这是论文原条件，不擅自削弱） |
| 联网检索可能返回噪声 | 污染提示、误导 agent | 关键词必须命中正文段落；注入时明确"可选信号、需验证" |

### 5.4 仍缺的东西（建议后续）

1. **跨轮记忆**：目前每轮独立冷启动，历史 run 的经验不回流（用户已明确要求 memory 不跨轮次，故不实现）。
2. **bge 嵌入的工程保障**：记忆 embedding 依赖本地 bge 模型与 HF cache 的 `refs/main`，换机器需重新准备（healthcheck 未覆盖）。
3. **联网检索的质量评估**：当前只记录抓到了什么，没有度量"注入内容是否真的被 agent 采纳并带来收益"，需要在报告里用 run 证据做定性分析。
4. **unseen task 的类别覆盖**：检索按已安装库组织，若 unseen 任务需要未安装的库（如 XGBoost），检索结果会偏窄。

## 六、验证与遗留

- **59 项离线测试全绿**（原 45 + 新增 14），含真实 bubblewrap 沙箱流水线测试；
- 遗留：① 504 扣费核对（新旧政策合计 ~24 笔 unknown，时间点可从各 run `cost.sqlite` 导出）；② 本地改动同步 GitHub；③ API key 更换；④ 最终 test 评测待团队正式决定；⑤ 联网检索改动尚未在完整 run 中验证效果（需下一轮实验）。
