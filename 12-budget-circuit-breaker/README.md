# 12-budget-circuit-breaker

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/12-budget-circuit-breaker.ipynb)　CPU 模拟器与单元测试可直接在 Colab 中运行。

AGT-12《死循环与预算熔断状态机：重复动作检测、步数与费用硬上限》配套 CPU 模拟器与单元测试。仅依赖 Python 3.10+ 标准库，共用 `common/agent_specs.py` 中的模型档位与计费基线。

## 文件说明

| 文件 | 作用 | 环境 |
|---|---|---|
| `sim_circuit_breaker.py` | 模拟四类死循环检测器在精确重复、乒乓震荡与语义漂移下的发现步数、四维硬预算熔断账、五态熔断状态机挽回率与多租户故障风暴防洪 | CPU |
| `test_circuit_breaker.py` | 12 项单元测试，覆盖三步周期检测、跨模型降档冷预填充、零进展死循环拦截、零误杀验证、5% 失控尾部吞账效应、反思注入挽回率、租户零爆炸半径隔离与 CLI 冒烟 | CPU |

## 运行命令

```bash
cd 12-budget-circuit-breaker
python3 -m unittest test_circuit_breaker.py -v
python3 sim_circuit_breaker.py --scenario all
```

## 单场景命令

```bash
python3 sim_circuit_breaker.py --scenario loop_detect
python3 sim_circuit_breaker.py --scenario budget_caps
python3 sim_circuit_breaker.py --scenario state_machine
python3 sim_circuit_breaker.py --scenario tenant_burst
```
