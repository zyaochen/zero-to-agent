# 11-multi-agent-isolation

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/11-multi-agent-isolation.ipynb)　CPU 模拟器与单元测试可直接在 Colab 中运行。

AGT-11《多 Agent 编排与子上下文隔离：扇出汇总、信息衰减与协调税核算》配套 CPU 模拟器与单元测试。仅依赖 Python 3.10+ 标准库，共用 `common/agent_specs.py` 中的模型档位与计费基线。

## 文件说明

| 文件 | 作用 | 环境 |
|---|---|---|
| `sim_multi_agent.py` | 模拟单 Agent 扁平上下文对比分层多 Agent 隔离账、扇出协调税与 Amdahl 加速拐点、多跳交接信息衰减、四种编排拓扑实算 | CPU |
| `test_multi_agent.py` | 13 项单元测试，覆盖单 Agent KV 缓存单调增长、K=1 零合并税、峰值上下文压降、扇出冲突税拐点、三跳信息保真度、拓扑性价比与 CLI 冒烟 | CPU |

## 运行命令

```bash
cd 11-multi-agent-isolation
python3 -m unittest test_multi_agent.py -v
python3 sim_multi_agent.py --scenario all
```

## 单场景命令

```bash
python3 sim_multi_agent.py --scenario isolation
python3 sim_multi_agent.py --scenario coord_tax
python3 sim_multi_agent.py --scenario attenuation
python3 sim_multi_agent.py --scenario topology
```
