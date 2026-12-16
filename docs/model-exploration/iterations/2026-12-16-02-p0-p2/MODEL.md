# VULCAN-2D v6.0 随机并联束与 P0–P2 修复

本版保留 v6.0 的 12 个核心参数，修复正向 SET 误触发反向应力的问题。进行连续多圈仿真时，推荐从并联束的 `simulate_autonomous_endurance` 入口开始。裸 1M 和带晶体管的 1T1M 共用核心电流方程，分别使用仪器限流和晶体管负载线。

## 模型入口

| 任务 | 实现 |
|---|---|
| 确定性电流与状态演化 | [unified_compact_v60.py](../../../../analysis/unified_compact_v60.py) |
| 状态相关的跳变、成丝与剥落 | [stochastic_jump_v60.py](../../../../analysis/stochastic_jump_v60.py) |
| 八通道并联束、热耦合、三态随机电报噪声与高场应力回复 | [parallel_bundle_v60.py](../../../../analysis/parallel_bundle_v60.py) |
| 同一器件与栅压内按 Origin 原始序号配对 | [origin_pairing.py](../../../../analysis/origin_pairing.py) |
| 七档与 15 组器件的评估入口 | [eval_v60_full_iv41_and_15cells.py](../../../../analysis/eval_v60_full_iv41_and_15cells.py) |
| 可持续获得实测历史时的辅助基线 | [observed_reset_history.py](../../../../analysis/observed_reset_history.py) |
| 同器件补测计划与离线校验 | [measurement/README.md](measurement/README.md) |

## 运行一组无需实测工作簿的模拟

在仓库根目录运行。以下是演示用的裸器件三角波，固定步时 20 ms、正向限流 1 mA。设置 `gate_v` 时还须提供正反向查表，示例见[并联束测试](../../../../tests/test_parallel_bundle_v60.py)。

```python
from pathlib import Path
import json
import numpy as np
from analysis.unified_compact_v60 import UnifiedCompactV60
from analysis.parallel_bundle_v60 import ParallelBundleStochasticV60

root = Path("docs/model-exploration/iterations")
source = next(root.glob("2026-12-09-01-*/iteration_2026_12_09_01_results.json"))
core = UnifiedCompactV60.from_dict(json.loads(source.read_text())["parameters"])
bank = ParallelBundleStochasticV60(core)
vs = np.r_[np.linspace(0, 5, 101), np.linspace(5, 0, 101)]
vr = np.r_[np.linspace(0, -2.5, 101), np.linspace(-2.5, 0, 101)]
out = bank.simulate_autonomous_endurance(vs, vr, n_cycles=8, n_chains=3,
                                        dt_step_s=0.020, seed=20261216)
print(out["g_hrs_end"].shape, out["stationary_hrs_quantiles_S"])
```

## 验证边界

- **P0** 修正通道电导转移、底值重复分配和随机电报噪声刷新概率随步长的缩放。跨圈传递通道、势垒、陷阱与应力状态。SET 与 RESET 只在原始编号匹配时配对，缺圈不按行号向前补齐。历史评分与新口径需分开解读。
- **P1** 默认启用高场应力回复。相对于完成守恒修复、尚未启用该机制的版本，裸 1M 自由演化低压回程的对数电流 RMSE 从 1.131 降到 0.649 decade，整段回程从 0.633 升到 0.651。低压尾部改善的同时，整段略有退化。可用 `ParallelBundleConfig(stress_recovery=False)` 复核。1.3 V 强态下集中出现的早期降流仍未解决。读取历史的统计基线与只输入电压波形的模拟有不同的信息条件。
- **P2** 多起点和剖面检验未支持替换核心参数。补测目录的脚本只生成计划并做离线校验，不控制仪器。新增同器件扫速、停留与噪声测量仍待采集。

上述回顾使用项目内部测量数据。按仓库的数据发布约定，原始工作簿、逐圈曲线、拟合缓存和本地完整实验记录保留在研究工作区。运行历史实验脚本需要另行具备相应输入。以下单元测试和上面的合成示例只需仓库提供的参数、查表和程序。

## 回归命令

验证环境为 Python 3.9、NumPy 1.23、SciPy 1.10、Matplotlib 3.7 和 openpyxl。

```sh
export PYTHONPATH="$PWD"
for name in unified_compact_v60 stochastic_jump_v60 parallel_bundle_v60 bundle_invariants origin_pairing observed_reset_history
do
  python -m unittest discover -s tests -p "test_${name}.py" -v || exit 1
done
(cd docs/model-exploration/iterations/2026-12-16-02-p0-p2/measurement && python -m unittest -v test_measurement)
```
