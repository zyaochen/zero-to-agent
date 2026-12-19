# 10-sandbox-permission-gate

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/10-sandbox-permission-gate.ipynb)　CPU 模拟器与单元测试可直接在 Colab 中运行。

AGT-10《确定性沙箱与权限分级：最小权限矩阵、审批门与高危命令拦截》配套 CPU 模拟器与单元测试。仅依赖 Python 3.10+ 标准库，共用 `common/agent_specs.py` 中的模型推理时延基线。

## 文件说明

| 文件 | 作用 | 环境 |
|---|---|---|
| `sim_sandbox_gate.py` | 模拟四级权限矩阵与审批疲劳、35 条命令语料上的确定性词法路径策略拦截器、四类沙箱运行时的密度与耗时账、审批门超时降级 SLA | CPU |
| `test_sandbox_gate.py` | 12 项单元测试，覆盖零逃逸零误报拦截、路径穿越、命令拼接、审批疲劳阈值、fail-closed 降级与 CLI 冒烟 | CPU |

## 运行命令

```bash
cd 10-sandbox-permission-gate
python3 -m unittest test_sandbox_gate.py -v
python3 sim_sandbox_gate.py --scenario all
```

## 单场景命令

```bash
python3 sim_sandbox_gate.py --scenario matrix
python3 sim_sandbox_gate.py --scenario interceptor
python3 sim_sandbox_gate.py --scenario sandbox
python3 sim_sandbox_gate.py --scenario approval_sla
```
