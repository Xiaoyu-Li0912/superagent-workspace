# Local Modifications / 本地修改声明

本目录由 AIAA3102 SuperAgent 课程项目基于以下上游代码修改并直接收录，非未经修改的上游发布版：

- Repository: https://github.com/InternScience/MLEvolve
- Base commit: `f4a37b96c948bfed6564e62f3229e0b38e908d33`
- Copyright 2026 MLEvolve Team, Shanghai Artificial Intelligence Laboratory
- License: Apache License 2.0，完整原文见 `LICENSE`，原有声明保持不变。
- Paper: Du et al., *MLEvolve: A Self-Evolving Framework for Automated Machine Learning Algorithm Discovery*, arXiv:2606.06473 (2026)。完整作者及 BibTeX 见 `README.md` 的 Citation。

## 已修改的上游文件

| 文件 | 课程集成修改 |
|---|---|
| `engine/agent_search.py` | 显式 integration 接口、课程数据概况与执行回调、记忆初始化失败明确报错；分支融合增加预算比例替代门槛（时间过半 OR 预算消耗≥`fusion_min_budget_fraction`），保留原时间门槛 |
| `engine/conditions.py` | 聚合/融合触发窗口增加预算比例替代通道（`fusion_min_budget_fraction`），原绝对小时窗口不变；新增可选 `budget_fraction()` 从课程 integration 读取消耗比例；终局保证（`fusion_final_slice_fraction`，默认 0.85）：预算消耗进入最后 15% 时即使无全局停滞也打开聚合窗口（保留分支材料前提）。**预算通道只有下限**：实测发现 0.95 上限会在调用数打满（比例=1.0）时关掉窗口，包括它本来要服务的终局聚合，已去掉上限 |
| `engine/execution.py` | 接入可信执行结果，允许合法的零 accuracy 结果 |
| `llm/__init__.py` | 显式 transport 接入课程统一 API/计费网关，传播受控停止信号 |
| `agents/draft_agent.py` | 为原草稿生成路径传递课程环境与实现协议；按 `coldstart_families` 给并行草稿分配互不相同的方法族，并把实现参考只在冷启动的两个时点注入（不预先注入任何领域经验） |
| `agents/coldstart_families.py` | 新增：冷启动时由模型自己提出 3–6 个方法族（含 `search_terms`），供并行分支各占一族的去重分配，避免所有分支从同一方案起步。`MAX_FAMILIES=6`、`MIN_FAMILIES=3`，模型给不出可用方案时回落到通用池 |
| `agents/debug_agent.py` | 为原调试路径传递课程环境与实现协议；调试时把课程侧按真实 traceback 检索到的参考注入该次提示 |
| `agents/coder/base_coder.py` | 单轮"模型请求→监督器检索→模型重写"工具回路：解析回答中的 `RESEARCH METHOD:`，调用课程 integration 检索通用方法并注入，最多重写一次；无请求/被拒绝/无结果时不重试也不多调用。详见 `docs/method-research.md` |
| `agents/coder/diff_coder/apply.py` | 补丁应用回归守卫 `code_is_usable()`：只在补丁把原本可解析的代码变成不可解析时拒绝并重试/回落，修复冲突标记泄漏进代码的问题（实测 coupon 22% 候选因此报废）。冲突标记仅用于诊断，不单独拒绝 |
| `agents/improve_agent.py` | 为原改进路径传递课程环境与实现协议 |
| `agents/code_review_agent.py` | 课程审查协议与 diff 响应集成 |
| `agents/result_parse_agent.py` | 将可信评分接入原结果分析与记忆路径，不采用 LLM 自报分数；metric schema 类型修正为 `["number", "null"]`（与自身描述"无指标时返回 null"一致，消除第三轮实测的 39 次解析失败与节点误标 buggy） |
| `agents/coder/stepwise_coder.py` | 原分阶段生成/合并路径传递课程实现说明 |
| `agents/prompts/environment.py` | 描述实际课程 CPU、沙箱和可用资源 |
| `agents/prompts/impl_guideline.py` | 课程 train/predict、持久化、数据及时间约束 |
| `agents/prompts/shared.py` | 输出、数据泄漏和可用资源提示与课程环境对齐 |
| `agents/prompts/validation_template_prompts.py` | 课程接口下的代码审查提示；新增 P0.3 可执行性检查（设计提案/伪代码/桩实现必须 needs_revision=True） |
| `engine/coldstart/*.json` | **保持上游原样，未做任何修改**。2026-11-19 教师裁决：模型不得加载知识库，课程侧此前新增的 `course_*` 映射与三类指引已全部撤回，文件已恢复为上游原版内容 |
| `config/config.yaml` | 新增 `fusion_min_budget_fraction` / `fusion_final_slice_fraction` 两个融合触发旋钮及注释；其余算法参数不变 |

## 新增文件

- `engine/scheduler.py`：从上游 `run.py` 抽取两阶段调度，供课程入口调用；保留顺序草稿、并行执行与续搜、journal 计步及排空逻辑。
- `agents/coldstart_families.py`：冷启动方法族提出与分配（见上表）。
- 本文件：来源、许可证与修改声明。修改文件顶部附本地修改提示，不改变算法行为。

原算法默认配置、节点选择、回传及停滞触发阈值继续由上游代码控制。必要差异包括课程数据协议、学校 API、结构化输出兼容、CPU 沙箱、可信 accuracy、预算和交付；不能据此宣称严格论文复现。详见仓库根 README 和 `docs/agent-runtime.md`。

`configs/mlevolve-integration.patch` 是此前集成补丁快照；普通克隆已经包含修改，不重复应用。后续算法改动直接在本目录开发，更新此声明及测试，并通过课程仓库 Git 历史记录；原版权与引用须继续保留。
