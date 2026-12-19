# 15-eval-driven-iteration

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/15-eval-driven-iteration.ipynb)　CPU 模拟器与单元测试可直接在 Colab 中运行。

AGT-15《离线与线上 Eval 驱动调优：回归集设计、Pass@k 统计与灰度对比》配套 CPU 模拟器与单元测试。仅依赖 Python 3.10+ 标准库，共用 `common/agent_specs.py` 中的模型档位与计费基线。

## 文件说明

| 文件 | 作用 | 环境 |
|---|---|---|
| `sim_eval_harness.py` | 模拟 Pass@k 与 Pass^k 统计分化、三层评分器校准与成本账、回归集样本量与配对检验功效曲线、以及四阶段线上灰度自动回滚 | CPU |
| `test_eval_harness.py` | 11 项单元测试，覆盖无偏 Pass@k 恒等式、三层混合评分器 Kappa 与误放行率、配对检验方差缩减、灰度越界回滚及 CLI 全场景 | CPU |

## 运行命令

```bash
cd 15-eval-driven-iteration
python3 -m unittest test_eval_harness.py -v
python3 sim_eval_harness.py --scenario all
```

## 单场景命令

```bash
python3 sim_eval_harness.py --scenario pass_k
python3 sim_eval_harness.py --scenario grader
python3 sim_eval_harness.py --scenario power
python3 sim_eval_harness.py --scenario canary
```
