# AGT-00｜索引｜从 0 开始 Agent 运行时与 Context Engineering：路线、章节与练习

> **定位**：把大模型 Agent 从「循环调一次 API 的原型脚本」演进成「上下文受控、工具幂等、权限分级、断电可续跑、预算硬熔断、靠 Eval 驱动迭代」的生产级运行时。本页是 16 章的入口、五阶段路线图与全书练习索引。
>
> **阅读方式**：先读导读与五阶段路线图，再按岗位挑一条主线；每读完一章，跑通对应目录的纯标准库 CPU 模拟器与单元测试，并在 Colab 或本地复算正文中的对照表。
>
> **配套代码**：全书配套代码位于 [zero-to-agent](../README.md)，共享定价与上下文缓存基线集中在 [common/agent_specs.py](../common/agent_specs.py)。全部 16 套模拟器与 185 个单测只依赖 Python 3.10+ 标准库，无 GPU 也能完整复算。

## 导读：先给结论

1. **长运行 Agent 的第一笔开销在二次增长的上下文前缀，而不在生成长度**。20 轮工具调用里每轮把全量历史重新送进模型，如果前缀缓存因为中段插入时间戳、动态工具列表或过早摘要压缩而频繁失效，单任务费用会直接放大 5 到 9 倍；先把上下文分成稳定区、按需工具区、工作轨迹区和外部记忆区，账本才能算平。
2. **工具数量一超过 30 个，Schema 本身就会先拖垮选择准确率与预算**。把几十台 MCP Server 的全量定义塞进系统提示词，不仅吞掉上万 token，还让模型在相似参数间反复选错；靠按需发现、增量结构化约束和副作用分级幂等键，才能在扩大工具面时不炸费用也不留脏状态。
3. **记忆系统最大的敌人在于幻觉污染与无界堆积，而不在召回量不够**。工作记忆和长期记忆必须经过写入筛选、时间衰减、冲突覆写与原文引用溯源；把事件日志做成可确定性回放的检查点，Agent 进程崩溃、宿主重启或审批暂停后才能无损续跑。
4. **生产级安全靠确定性沙箱、审批门与预算熔断，而不是靠在系统提示词里写一句请勿删库**。把文件系统、网络和命令执行收进最小权限矩阵，把多 Agent 扇出放进隔离子上下文，再配重复动作检测与费用硬上限状态机，才能把失控爆炸半径锁死在单次任务之内。
5. **不建 Trace 归因和离线 Eval 回归集，调优永远在碰运气**。一次任务失败可能是模型推理错、提示词歧义、工具返回脏数据或检索漏召回；先按四层定位根因，再用 Pass@k 与灰度对照验证每一版改动，最后接进生产网关配置多模型降级与 SLO 预算告警。

![十六章分五阶段，把最小循环演进为生产级 Agent 运行时](assets/00-index/fig-01.svg)

## 第 1 章：全书组织与五层架构

### 1.1 五个阶段与出口能力

十六章依次按「上下文、工具、记忆、运行、治理」五个阶段排列，每一章都用同一套 Token 与时延账本把定性讨论落成可验证数字：

| 阶段 | 章节 | 解决的核心问题 | 读完可交付的产物 |
|---|---|---|---|
| **上下文** | AGT-01 至 AGT-03 | 搭出最小消息状态机，算清四区 Token 预算与前缀缓存费用，划定滑窗与结构化摘要的触发边界 | 一套可复算单任务费用与缓存命中率的上下文预算方案 |
| **工具** | AGT-04 至 AGT-06 | 控制 Tool Schema 与结构化输出的重试放大，用 MCP 按需加载治工具爆炸，设计副作用分级与幂等恢复状态机 | 一份 MCP 工具延迟加载与幂等补偿设计规范 |
| **记忆** | AGT-07 至 AGT-09 | 划分工作记忆与长期记忆写入规则，融合 BM25、向量与重排并去重溯源，实现事件日志与断点续跑 | 一套带防污染校验与可回放日志的持久状态存储方案 |
| **运行** | AGT-10 至 AGT-13 | 建设最小权限沙箱与审批门，隔离多 Agent 子上下文并核算协调税，建立死循环熔断与异步后台监控调度 | 一份包含审批矩阵、熔断阈值与背压策略的运行时安全配置 |
| **治理** | AGT-14 至 AGT-16 | 建立四层 Trace 根因归因，用离线回归集与线上灰度验证改动，接入生产网关实现降级路由与 SLO 成本控制 | 一套 12 条生产上线清单与持续评测回归流水线 |

![生产 Agent 靠五层解耦，上下文与权限控制面决定上限](assets/00-index/fig-02.svg)

### 1.2 统一模型档位与计费基线

为了让 16 章的费用、首字时延和缓存命中对比保持同口径，全部模拟器共用 [common/agent_specs.py](../common/agent_specs.py) 中的四档模型基线（Frontier-Reasoning、Balanced-Workhorse、Fast-Router-Worker 与 Self-Hosted-35B-A3B），统一计算未命中输入、命中前缀缓存输入与输出三段费用和墙钟时延。

## 第 2 章：十六章完整清单

### 2.1 上下文：状态机、四区预算与压缩边界

| 章节 | 核心问题 | 代码目录与 Colab |
|---|---|---|
| [AGT-01｜上下文｜Agent 运行时最小闭环：消息状态机、推理成本拆账与终止条件](./01-agent-loop-ledger.md) | 消息状态机如何定义终止条件，多轮循环的 Token 费用为何呈二次方增长 | [01-agent-loop-ledger](../01-agent-loop-ledger) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/01-agent-loop-ledger.ipynb) |
| [AGT-02｜上下文｜上下文窗口账本与 Token 经济：四区切分、前缀缓存命中与单任务费用](./02-context-budget-economics.md) | 四区上下文各自怎么定预算，前缀缓存命中率从 20% 提到 85% 省多少钱 | [02-context-budget-economics](../02-context-budget-economics) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/02-context-budget-economics.ipynb) |
| [AGT-03｜上下文｜历史压缩与摘要失真控制：滑窗、结构化压缩与 KV 缓存失效边界](./03-compaction-summarization.md) | 什么时候该触发压缩而不打碎前缀缓存，如何衡量摘要丢失关键事实的代价 | [03-compaction-summarization](../03-compaction-summarization) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/03-compaction-summarization.ipynb) |

### 2.2 工具：Schema 约束、MCP 与幂等恢复

| 章节 | 核心问题 | 代码目录与 Colab |
|---|---|---|
| [AGT-04｜工具｜Tool Schema 与增量结构化输出：语法约束开销、参数校验与重试放大](./04-tool-schema-structured.md) | 嵌套 Schema 对语法编译和重试率有多大影响，如何把参数纠错成本压到最低 | [04-tool-schema-structured](../04-tool-schema-structured) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/04-tool-schema-structured.ipynb) |
| [AGT-05｜工具｜MCP 协议与按需工具加载：工具爆炸陷阱、延迟发现与多 Server 隔离](./05-mcp-ondemand-loading.md) | 接入 80 个 MCP 工具时为何必须延迟加载，多 Server 崩溃与凭据隔离怎么做 | [05-mcp-ondemand-loading](../05-mcp-ondemand-loading) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/05-mcp-ondemand-loading.ipynb) |
| [AGT-06｜工具｜幂等调用与错误恢复：副作用分级、回滚补偿与退避重试状态机](./06-idempotency-error-recovery.md) | 只读、可逆写和不可逆写怎样区分重试策略，超时未知结果下如何防重复扣款 | [06-idempotency-error-recovery](../06-idempotency-error-recovery) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/06-idempotency-error-recovery.ipynb) |

### 2.3 记忆：分层存储、混合检索与断点续跑

| 章节 | 核心问题 | 代码目录与 Colab |
|---|---|---|
| [AGT-07｜记忆｜工作记忆与长期记忆分层：写入筛选、时间衰减与防污染校验](./07-memory-hierarchy.md) | 什么事实该进长期记忆，时间衰减与置信度门控如何拦截幻觉自我强化 | [07-memory-hierarchy](../07-memory-hierarchy) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/07-memory-hierarchy.ipynb) |
| [AGT-08｜记忆｜混合检索与引用溯源：BM25、向量、重排融合与上下文片段去重](./08-hybrid-retrieval-grounding.md) | RRF 融合、交叉编码重排与冗余片段去重如何同时保住召回率与上下文预算 | [08-hybrid-retrieval-grounding](../08-hybrid-retrieval-grounding) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/08-hybrid-retrieval-grounding.ipynb) |
| [AGT-09｜记忆｜状态持久化与断点续跑：事件日志、确定性回放与跨进程接管](./09-checkpoint-resume.md) | 追加事件日志加周期快照怎么支持秒级恢复，跨进程接管时如何保住工具幂等 | [09-checkpoint-resume](../09-checkpoint-resume) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/09-checkpoint-resume.ipynb) |

### 2.4 运行：沙箱权限、多 Agent、熔断与异步调度

| 章节 | 核心问题 | 代码目录与 Colab |
|---|---|---|
| [AGT-10｜运行｜确定性沙箱与权限分级：最小权限矩阵、审批门与高危命令拦截](./10-sandbox-permission-gate.md) | 如何在不拖慢日常只读操作的前提下拦住高危写操作与凭据外泄 | [10-sandbox-permission-gate](../10-sandbox-permission-gate) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/10-sandbox-permission-gate.ipynb) |
| [AGT-11｜运行｜多 Agent 编排与子上下文隔离：扇出汇总、信息衰减与协调税核算](./11-multi-agent-isolation.md) | 多 Agent 什么时候真比单 Agent 省钱提速，协调税与信息压缩损失如何算 | [11-multi-agent-isolation](../11-multi-agent-isolation) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/11-multi-agent-isolation.ipynb) |
| [AGT-12｜运行｜死循环与预算熔断状态机：重复动作检测、步数与费用硬上限](./12-budget-circuit-breaker.md) | 怎样识别语义打转与工具失败死循环，步数、时延与美元三把熔断闸怎么定 | [12-budget-circuit-breaker](../12-budget-circuit-breaker) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/12-budget-circuit-breaker.ipynb) |
| [AGT-13｜运行｜长任务异步调度与后台监控：事件流通知、排队背压与超时治理](./13-async-long-tasks.md) | 耗时数十分钟的后台任务如何避免盲轮询烧缓存，排队背压与心跳超时怎么配 | [13-async-long-tasks](../13-async-long-tasks) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/13-async-long-tasks.ipynb) |

### 2.5 治理：Trace 归因、Eval 迭代与生产上线

| 章节 | 核心问题 | 代码目录与 Colab |
|---|---|---|
| [AGT-14｜治理｜Trace 归因与逐层定位：模型、提示、工具与检索四层根因拆解](./14-trace-attribution.md) | 面对上千条失败轨迹怎样快速归因到具体一层，避免把工具故障当成模型变笨 | [14-trace-attribution](../14-trace-attribution) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/14-trace-attribution.ipynb) |
| [AGT-15｜治理｜离线与线上 Eval 驱动调优：回归集设计、Pass@k 统计与灰度对比](./15-eval-driven-iteration.md) | 随机采样波动下怎么算最小回归样本量，离线 Pass@k 与线上灰度如何对齐 | [15-eval-driven-iteration](../15-eval-driven-iteration) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/15-eval-driven-iteration.ipynb) |
| [AGT-16｜治理｜生产网关接入与 SLO 成本上线：多模型降级、配额治理与 12 条上线清单](./16-production-gateway-slo.md) | 高峰限流时怎样优雅降级模型档位，生产 Agent 上线前逐项核对哪 12 件事 | [16-production-gateway-slo](../16-production-gateway-slo) · [Colab](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/16-production-gateway-slo.ipynb) |

## 第 3 章：按角色挑阅读主线

- **应用与 Agent 架构师（控制单任务成本与上下文质量）**：先读第 01 至 05 章，再补第 07、08、11 章，把四区预算、前缀缓存、MCP 按需加载和子上下文隔离先搭牢。
- **平台与安全工程师（上线长运行与高权限执行 Agent）**：主读第 06、09、10、12、13、16 章，重点建设幂等恢复、断点续跑、最小权限审批门与费用熔断。
- **质量与评测工程师（把调优从凭感觉改成数据驱动）**：主读第 04、08、14、15、16 章，建立四层 Trace 归因看板与统计显著的 Eval 回归门。

---

[开始阅读第 1 章：Agent 运行时最小循环](./01-agent-loop-ledger.md)
