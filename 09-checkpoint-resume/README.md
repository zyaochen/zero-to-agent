# 09-checkpoint-resume

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/09-checkpoint-resume.ipynb)　CPU 模拟器和单元测试可以直接在 Colab 中运行。

AGT-09《状态持久化与断点续跑：事件日志、确定性回放与跨进程接管》配套 CPU 模拟器与单元测试。仅依赖 Python 3.10+ 标准库，共用 `common/agent_specs.py` 中的模型档位与计费基线。

## 文件说明

| 文件 | 作用 | 环境 |
|---|---|---|
| `sim_checkpoint.py` | 模拟四种持久化策略写放大与恢复延迟、第 40 轮崩溃恢复成本账、三类重试机制的幂等性审计、跨进程租约接管与纪元围栏 | CPU |
| `test_checkpoint.py` | 12 项单元测试，覆盖写放大压缩、重放步数上限、冷热 KV 恢复账、确定性幂等键、纪元防脑裂与 CLI 冒烟 | CPU |

## 运行命令

```bash
cd 09-checkpoint-resume
python3 -m unittest test_checkpoint.py -v
python3 sim_checkpoint.py --scenario all
```

## 单场景命令

```bash
python3 sim_checkpoint.py --scenario storage
python3 sim_checkpoint.py --scenario crash_cost
python3 sim_checkpoint.py --scenario idempotency
python3 sim_checkpoint.py --scenario handover
```
