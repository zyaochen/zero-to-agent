# 从 0 开始 Agent 运行时与 Context Engineering（zero-to-agent）

[![CI](https://github.com/zyaochen/zero-to-agent/actions/workflows/check.yml/badge.svg)](https://github.com/zyaochen/zero-to-agent/actions/workflows/check.yml)
[![Pages](https://github.com/zyaochen/zero-to-agent/actions/workflows/pages.yml/badge.svg)](https://github.com/zyaochen/zero-to-agent/actions/workflows/pages.yml)

在线阅读：[https://zyaochen.github.io/zero-to-agent/](https://zyaochen.github.io/zero-to-agent/)，全站索引：[zyaochen.github.io](https://zyaochen.github.io/)

## 这套书讲什么

把大模型 Agent 从「能调工具的原型脚本」演进到「上下文受控、工具幂等、记忆防污染、沙箱可审批、预算能熔断、靠 Eval 驱动迭代」的生产级运行时。全书 16 章，按 **上下文、工具、记忆、运行、治理** 五个阶段推进，每章配纯 Python 3.10+ 标准库 CPU 模拟器、单元测试与 Colab 练习本，没有 GPU 也能复算正文里的每一张数据表。

## 30 秒试一下

```bash
git clone https://github.com/zyaochen/zero-to-agent.git
cd zero-to-agent/02-context-budget-economics
python3 sim_context_budget.py --scenario all
```

也可以直接打开任一章的 Colab 链接，在默认 CPU 运行时里执行全部单元测试与仿真场景。

## 十六章目录

| 章 | 阶段 | 主题 | 书稿 | 代码与单测 | Colab |
|---|---|---|---|---|---|
| 01 | 上下文 | Agent 运行时最小循环：消息状态机与推理成本拆账 | [AGT-01](book/01-agent-loop-ledger.md) | [01-agent-loop-ledger/](01-agent-loop-ledger/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/01-agent-loop-ledger.ipynb) |
| 02 | 上下文 | 上下文窗口账本与 Token 经济：四区切分与前缀缓存 | [AGT-02](book/02-context-budget-economics.md) | [02-context-budget-economics/](02-context-budget-economics/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/02-context-budget-economics.ipynb) |
| 03 | 上下文 | 历史压缩与摘要失真控制：滑窗与 KV 缓存失效边界 | [AGT-03](book/03-compaction-summarization.md) | [03-compaction-summarization/](03-compaction-summarization/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/03-compaction-summarization.ipynb) |
| 04 | 工具 | Tool Schema 与增量结构化输出：约束与重试放大 | [AGT-04](book/04-tool-schema-structured.md) | [04-tool-schema-structured/](04-tool-schema-structured/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/04-tool-schema-structured.ipynb) |
| 05 | 工具 | MCP 协议与按需工具加载：延迟发现与 Server 隔离 | [AGT-05](book/05-mcp-ondemand-loading.md) | [05-mcp-ondemand-loading/](05-mcp-ondemand-loading/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/05-mcp-ondemand-loading.ipynb) |
| 06 | 工具 | 幂等调用与错误恢复：副作用分级与回滚状态机 | [AGT-06](book/06-idempotency-error-recovery.md) | [06-idempotency-error-recovery/](06-idempotency-error-recovery/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/06-idempotency-error-recovery.ipynb) |
| 07 | 记忆 | 工作记忆与长期记忆分层：写入筛选与防污染校验 | [AGT-07](book/07-memory-hierarchy.md) | [07-memory-hierarchy/](07-memory-hierarchy/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/07-memory-hierarchy.ipynb) |
| 08 | 记忆 | 混合检索与引用溯源：BM25、向量、重排与去重 | [AGT-08](book/08-hybrid-retrieval-grounding.md) | [08-hybrid-retrieval-grounding/](08-hybrid-retrieval-grounding/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/08-hybrid-retrieval-grounding.ipynb) |
| 09 | 记忆 | 状态持久化与断点续跑：事件日志与确定性回放 | [AGT-09](book/09-checkpoint-resume.md) | [09-checkpoint-resume/](09-checkpoint-resume/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/09-checkpoint-resume.ipynb) |
| 10 | 运行 | 确定性沙箱与权限分级：最小权限矩阵与审批门 | [AGT-10](book/10-sandbox-permission-gate.md) | [10-sandbox-permission-gate/](10-sandbox-permission-gate/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/10-sandbox-permission-gate.ipynb) |
| 11 | 运行 | 多 Agent 编排与子上下文隔离：扇出与协调税核算 | [AGT-11](book/11-multi-agent-isolation.md) | [11-multi-agent-isolation/](11-multi-agent-isolation/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/11-multi-agent-isolation.ipynb) |
| 12 | 运行 | 死循环与预算熔断状态机：重复动作与费用硬上限 | [AGT-12](book/12-budget-circuit-breaker.md) | [12-budget-circuit-breaker/](12-budget-circuit-breaker/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/12-budget-circuit-breaker.ipynb) |
| 13 | 运行 | 长任务异步调度与后台监控：事件流与背压超时治理 | [AGT-13](book/13-async-long-tasks.md) | [13-async-long-tasks/](13-async-long-tasks/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/13-async-long-tasks.ipynb) |
| 14 | 治理 | Trace 归因与逐层定位：模型、提示、工具与检索拆解 | [AGT-14](book/14-trace-attribution.md) | [14-trace-attribution/](14-trace-attribution/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/14-trace-attribution.ipynb) |
| 15 | 治理 | 离线与线上 Eval 驱动调优：回归集与 Pass@k 统计 | [AGT-15](book/15-eval-driven-iteration.md) | [15-eval-driven-iteration/](15-eval-driven-iteration/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/15-eval-driven-iteration.ipynb) |
| 16 | 治理 | 生产网关接入与 SLO 成本上线：降级与 12 条清单 | [AGT-16](book/16-production-gateway-slo.md) | [16-production-gateway-slo/](16-production-gateway-slo/) | [Open](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/16-production-gateway-slo.ipynb) |

## 本地运行全部检查

```bash
ruff check common tools docs-site [0-9][0-9]-*
python3 -m unittest discover -s docs-site
python3 -m unittest discover -s tools
for t in common/test_*.py [0-9][0-9]-*/test_*.py; do (cd "$(dirname "$t")" && pytest -q "$(basename "$t")"); done
python3 tools/check_book.py --all
python3 tools/check_style.py --all
```

## 限制

- 本仓库的 `sim_*.py` 是纯 Python 标准库的机制与账本模拟器，用来对齐 Token 预算、前缀缓存命中率、权限边界和排队时延的量级，不是可直接替代完整生产框架的 SDK。
- 模型单价与吞吐基线集中在 `common/agent_specs.py`（核对于 2026 年底主流公开定价），换模型或换网关供应商时请按真实账单校准。
- Colab notebook 只包含可在默认 CPU 运行时运行的单元测试与仿真命令，不调用外部付费 API。

## 许可

MIT License，详见 [LICENSE](LICENSE)。
