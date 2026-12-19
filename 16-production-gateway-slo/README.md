# 16-production-gateway-slo

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-agent/blob/main/colab/16-production-gateway-slo.ipynb)　CPU 模拟器与单元测试可直接在 Colab 中运行。

AGT-16《生产网关接入与 SLO 成本上线：多模型降级、配额治理与 12 条上线清单》配套 CPU 模拟器与单元测试。仅依赖 Python 3.10+ 标准库，共用 `common/agent_specs.py` 中的模型档位与有效前缀缓存命中率公式。

## 文件说明

| 文件 | 作用 | 环境 |
|---|---|---|
| `sim_prod_slo.py` | 模拟分层语义路由与前缀缓存亲和成本账、主区 10 分钟故障下的三级熔断降级可用性、8 倍噪声突刺下的三轴租户配额隔离、以及 12 条上线核对清单的候选版本评审 | CPU |
| `test_prod_slo.py` | 10 项单元测试，覆盖语义路由成本压降、三级熔断 99.9% 可用性红线、P0 租户零波及与噪声限流、12 条清单唯一编码与 GO/NO-GO 裁决及 CLI 全场景 | CPU |

## 运行命令

```bash
cd 16-production-gateway-slo
python3 -m unittest test_prod_slo.py -v
python3 sim_prod_slo.py --scenario all
```

## 单场景命令

```bash
python3 sim_prod_slo.py --scenario routing
python3 sim_prod_slo.py --scenario failover
python3 sim_prod_slo.py --scenario quota
python3 sim_prod_slo.py --scenario checklist
```
