# VULCAN-2D

历次模型改动、物理解释、误差与原始曲线见 [模型探索记录](docs/model-exploration/README.md)，更新至 **2026-12-16**。
每次模型更新按[迭代协议](docs/model-exploration/PROTOCOL.md)归档，并使用[记录模板](docs/model-exploration/ITERATION_TEMPLATE.md)。

## 2026-12-16 · v6.0 随机并联束与 P0–P2 修复

以 [UnifiedCompactV60](analysis/unified_compact_v60.py) 为确定性核心。[并联束](analysis/parallel_bundle_v60.py)支持按时间步更新、跨圈续算和高场应力回复。[模型说明与测试命令](docs/model-exploration/iterations/2026-12-16-02-p0-p2/MODEL.md)记录了适用条件、配对修正、裸器件回程改善和仍未解决的强态突降问题。下方历史结果沿用当时的筛选和配对方式。

## 2026-12-10 进展与交接说明（`v5.1` → `v6.0`）

本轮基于 `v5.0`（`2026-12-07-01` 时间域模型）完成了两次归档迭代，主线已升级至 **`UnifiedCompactV60` + `HierarchicalVariabilityV60`（`v6.0`，12 共享材料参数，路线 A 去补丁第一性原理统一模型）**：

- **迭代 `2026-12-08-01`（`v5.1` 过渡诊断基线）**：冻结 `v5.0` 参数下验证裸 `1M` 多通道金属塞接触扩展区焦耳热与高反偏平衡（[记录](docs/model-exploration/iterations/2026-12-08-01-裸1M金属塞缩颈焦耳热与高反偏缺陷平衡RESET去程打磨/README.md)），裸 `1M` 闭环 `SET→RESET` 首破 `1.0` 至 `0.984 dec`。
- **迭代 `2026-12-09-01`（`v6.0` 论文主线候选，推荐直接接手）**：彻底删除 `10` 次方 `sinter_gate`、正反偏双热阻、`12 MK/W` 尖峰与 `m_core` 补丁，正反偏统一单一薄膜并联热阻 $R_{\text{th}}(G)$、负载线自限 Eyring 生长与有界 Mott–Cabrera 配位溶解势垒（[完整说明与评分](docs/model-exploration/iterations/2026-12-09-01-去补丁化统一第一性原理紧凑模型v6.0/README.md)）：
  - **严格零泄漏标定**：仅在 `Bare 1M [:14]` + `0.9 V [:70]` + `1.3 V [:70]`（仅 2 档栅压）上拟合 12 参数，全部位于物理区间内部（`37.8%–58.1%` 零触边）。
  - **跨栅压与独立器件**：零样本 `1.1 V Fig. 2c`（`1.00 V/s`）`RESET` 去程砍半至 **`0.379 dec`**（`Full-Loop = 0.313 dec`）；`1.3 V` 消除 `-0.75 V` 热断崖，全量去程 `p15–p85` 覆盖率由 `9.1%/14.4%` 跃升至 **`60.9%/68.0%`**；`0.9 V` 留出回程覆盖率 **`71.7%`**；裸 `1M` 留出 `SET = 0.805 dec`（历史最佳）、闭环 `0.984 dec`。
  - **完整 7 档 `IV41` + 15 颗阵列器件（2,152 对）100% 零样本复核**：15 器件零样本 `Full-Loop` 中位 **`0.474 dec`**（与 `v5.0` 持平、较 `v4.4` 降 `53.7%`）、`RESET` 中位 **`0.792 dec`**（较 `v4.4` 降 `58.0%`）；**D2D+C2C 蒙特卡洛 `RESET` 覆盖率由 `v5.0` 的 `57.2%` 跃升至 `66.1%`**（整环 `79.5%`）；7 档合并 `SET/RESET = 0.206 / 1.014 dec`（未见 `1.5 V` 盲推 `0.660 dec`）。

### 拉取后快速验证与接手入口

- **核心模型代码**：[`analysis/unified_compact_v60.py`](analysis/unified_compact_v60.py)（参数快照位于 [`iteration_2026_12_09_01_results.json`](docs/model-exploration/iterations/2026-12-09-01-去补丁化统一第一性原理紧凑模型v6.0/iteration_2026_12_09_01_results.json)）
- **演示 / 顶刊风格成品图（7 张 300 DPI）**：[`docs/model-exploration/iterations/2026-12-09-01-去补丁化统一第一性原理紧凑模型v6.0/final_ppt_figures/`](docs/model-exploration/iterations/2026-12-09-01-去补丁化统一第一性原理紧凑模型v6.0/final_ppt_figures/)

```bash
# 1) 跑全部单元测试（v4.2–v6.0，应全部 36/36 OK）
MPLCONFIGDIR=/tmp/vulcan-mpl OPENBLAS_NUM_THREADS=1 \
  python3 -m unittest discover -s tests -p 'test_unified_compact_v*.py' -v

# 2) 用仓库内 8 份工作簿复现 v6.0 基准与物理机制图
MPLCONFIGDIR=/tmp/vulcan-mpl OPENBLAS_NUM_THREADS=1 \
  python3 analysis/run_iteration_2026_12_09_01.py

# 3) （需本地原始大表）复现完整 7 档 IV41 + 15 颗阵列器件全量盲测与图 4/5
MPLCONFIGDIR=/tmp/vulcan-mpl OPENBLAS_NUM_THREADS=1 \
  python3 analysis/eval_v60_full_iv41_and_15cells.py --workbook /path/to/不同栅压_原始曲线数据.xlsx

# 4) 重新生成顶刊风格 PPT 图 1–3
MPLCONFIGDIR=/tmp/vulcan-mpl OPENBLAS_NUM_THREADS=1 \
  python3 analysis/make_final_ppt_figures.py
```

- **建议下一步接手方向**：
  1. 若希望继续微调 7 档 `IV41` 精度，可在严格保持 12 参去补丁结构下，用 `IV41 0.9–1.3 V` 五档前 70%（与 `v5.0` 同训练口径，保留 `1.4/1.5 V` 与 15 器件 100% 盲测）做一次对照标定；
  2. 补测不同脉宽 / 零偏停留时间数据以验证时间域动力学外推，并将 `UnifiedCompactV60` 接入 `vulcan2d/` 桌面交互引擎或 SPICE 阵列仿真。

---

最新研究代码与复现范围见 [2026-09-21 同步说明](docs/RESEARCH_SYNC_2026-09-21.md)。
当前工作转向测量背景与独立可重复性核实；微观机制尚未闭合。

**2026-11-03 correction:** the requested unification is **1R versus 1T1R**:
one h-BN current/state model under different external circuit constraints.
The transistor repair below did not establish that material-model unification.
The shared-kernel candidate and its unvalidated scope are described in
[the current status](analysis/SHARED_HBN_STATUS_2026-11-03.md).
The Nature Au–Ti–h-BN–W comparison uses the same nominal stack and geometry,
with different cells and external current-limiting circuits; see the
[source and parameter check](analysis/NATURE_1R_1T1R_PROVENANCE_2026-11-03.md).
The subsequent joint experiment uses [`shared_gap.py`](vulcan2d/shared_gap.py):
one current/state law, shared material parameters and continuous SET→RESET state.
Original bare and series-device workbooks were recovered from Git for the
[declared joint benchmark](analysis/SHARED_GAP_JOINT_PLAN_2026-11-03.md).
See the [joint results and remaining errors](analysis/SHARED_GAP_JOINT_RESULTS_2026-11-03.md).
This research candidate has remaining fit errors and does not replace desktop defaults.

The [subsequent refinement and evidence report](analysis/SHARED_GAP_REFINEMENT_RESULTS_2026-11-03.md)
adds independently checked adaptive integration, training-only error decomposition,
and a conditional structural contradiction in the original SET transport/state law.
Accurate recalibration and RESET-block calibration are retained as comparison
baselines. A shared extra voltage term was tested, including frozen-parameter
ablation; the tested trajectories still fail the measured increasing-resistance
trend. None of these results establishes an accurate microscopic explanation.
The original and rejected candidates, numerical failures and source hashes are
preserved under `analysis/shared_gap_refinement_2026-11-03/`.

**2026-10-29 update:** research v0.13.1 uses a shared signed measured transistor
law for standalone 1T and both 1T1R phases, and rejects contradictory per-phase
transistor parameters. Default fitted curves are unchanged. Normal-operation
evaluation now targets cycles 4--53 following the advisor's scope correction;
startup records are retained. See the
[repair and evidence report](analysis/UNIFIED_TRANSISTOR_REPAIR_2026-10-29.md).
This establishes circuit consistency, not a unique microscopic mechanism.

The research API uses the v0.12 quasi-static SET/RESET laws with the v0.13
handoff-domain audit. After calibration it receives the two voltage waveforms
and gate voltage, without target currents. Its SET and RESET states use
different transport envelopes; a partial SET endpoint is rejected because
that cross-polarity mapping has not been calibrated. See
[`vulcan2d/README_v0.13.md`](vulcan2d/README_v0.13.md) for the current API,
all-cycle validation and scientific limits. The archived
[`v0.12 report`](vulcan2d/README_v0.12.md) remains the numerical baseline.

**V**ariability-aware **U**nified simulator for **L**ayered-material **C**onduction **AN**alysis.

A reduced-order device simulator for **h-BN 1T1M**, based on Zhu et al.,
*Nature* 618, 57–62 (2023). The current research path uses measured transistor
load lines and polarity-specific h-BN transport/state laws. The interactive
3D UI still uses the earlier distributed-patch model and has not been migrated
to v0.13. The architecture and desktop instructions below describe that legacy
interface. Its patch visualization is not a microscopic validation of the
current research equations.

> Fudan University FDUROP 曦源项目. Advisor: 朱凯晨 (Zhu Kaichen). The model is calibrated
> against the group's hybrid 2D/CMOS h-BN 1T1M measurements (`1T1M写入/擦除.xlsx`).

## Architecture

Two processes during development:

```
┌─────────────────────────┐        HTTP /simulate        ┌──────────────────────────┐
│  Python engine           │ ───────────────────────────▶ │  TypeScript + Three.js UI │
│  vulcan2d/  (validated    │   model + measured I-V loops │  (Vite / Electron)        │
│  distributed-path model)  │ ◀───────────────────────────  │  3D device + I-V plot     │
└─────────────────────────┘                               └──────────────────────────┘
```

The calibrated model stays in Python (`vulcan2d/`, where the model research happens); the
UI fetches simulated + measured loops and renders them. (A later step can port the model
into TypeScript for a single double-click desktop binary.)

## Run

Two terminals:

```bash
# 1) physics engine  (needs a Python with numpy/scipy/pandas/openpyxl)
npm run engine            # → http://127.0.0.1:8000   (override interpreter with VULCAN_PY=…)

# 2) UI
npm run dev               # → http://localhost:5173
```

The UI shows "engine ✓" when connected. `npm run electron` packages the desktop window
(point it at a running engine).

## Desktop app (send to others)

Builds a double-click app with the Python engine bundled as a sidecar — recipients
need no Python, Node, or terminal.

```bash
npm run dist:mac     # → release/VULCAN-2D-<ver>-arm64.dmg   (Apple Silicon)
npm run dist:win     # → Windows installer (must be run ON Windows)
```

Pipeline: `scripts/build_engine.sh` (PyInstaller → a numpy-only engine binary, no raw
data inside) → `vite build` → electron-builder (bundles the engine as `extraResources`;
`electron/main.cjs` spawns it on launch and kills it on quit) → `scripts/afterPack.cjs`
ad-hoc code-signs the app (required for Apple Silicon).

Notes for recipients:
- The app is **ad-hoc signed but NOT Apple-notarized** (no paid Developer ID). Any copy
  received via download / WeChat / AirDrop gets a quarantine flag, so the first open shows
  *"Apple cannot verify…"*. To open it (once):
  - **Terminal:** `xattr -dr com.apple.quarantine /Applications/VULCAN-2D.app`, then double-click; **or**
  - **GUI (macOS 15/26):** try to open → click *Done* → **System Settings → Privacy & Security**
    → **Open Anyway** → confirm. (On macOS 15+, the old *right-click → Open* no longer bypasses this.)
  - To remove the prompt entirely, the app must be **Apple-notarized** (paid Developer ID) —
    wire signing+notarization into the build if the group has an account.
- Builds are per-platform: the macOS arm64 `.dmg` won't run on Intel Macs or Windows —
  build those on the respective OS.

## What the simulator does

- **I–V · model vs measured** — the model's SET / RESET median loops (amber) overlaid on
  the measured cell (grey), with a 10–90% variability band. The validation readout below
  shows V_set, V_reset, R_HRS, R_LRS, I_cc and the memory window, model / data.
- **3D device · soft-breakdown patches** — K coarse-grained local regions that light up
  progressively as φ̄ rises during SET. They are not a literal count or geometry of
  filaments; each can represent a defect bridge, metal-assisted path, or CAFM hotspot.
- **Live controls** — compliance I_cc, sub-populations K, variability σ, MC cycles,
  re-sample. Each re-queries the engine.

## The model (`vulcan2d/`)

See [vulcan2d/README_v0.3.md](vulcan2d/README_v0.3.md) for the equations and validation,
and [analysis/MODEL_REVIEW_2026-07-14.md](analysis/MODEL_REVIEW_2026-07-14.md) for the
reliability review. The paper-ready derivation and evidence grading are in
[analysis/LITERATURE_THEORY_REVIEW_2026-07-14.md](analysis/LITERATURE_THEORY_REVIEW_2026-07-14.md),
with citations in [references/vulcan2d_theory.bib](references/vulcan2d_theory.bib).
The advisor's proposed 1R/1T1R--CAFM--XTEM--atomistic paper logic is mapped in
[analysis/PAPER_EVIDENCE_CHAIN_2026-07-14.md](analysis/PAPER_EVIDENCE_CHAIN_2026-07-14.md).
The focused Zhu Kaichen/Mario Lanza h-BN literature audit, two-regime mechanism,
and testable predictions are in
[analysis/ZHU_LANZA_HBN_PHYSICS_REVIEW_2026-07-15.md](analysis/ZHU_LANZA_HBN_PHYSICS_REVIEW_2026-07-15.md).
The newly added sputtered h-BN CAFM current maps and 4,866-spot projected-area
distribution are analyzed in
[analysis/AFM_DATA_REVIEW_2026-07-14.md](analysis/AFM_DATA_REVIEW_2026-07-14.md),
with a reproducible parser and figure in `analysis/analyze_afm_spots.py`.
The v0.5 protocol correction, optional CAFM geometric prior, and 1.1 V gate
holdout are documented in [vulcan2d/README_v0.5.md](vulcan2d/README_v0.5.md)
and [analysis/V5_DATA_CONSTRAINED_PHYSICS_2026-07-26.md](analysis/V5_DATA_CONSTRAINED_PHYSICS_2026-07-26.md).
The measured reverse-transistor de-embedding and inverse RESET-state
identification are documented in [vulcan2d/README_v0.7.md](vulcan2d/README_v0.7.md),
with the machine-readable audit in
[analysis/v7_reset_identification_summary.json](analysis/v7_reset_identification_summary.json).
The read-initialized RESET prediction, endpoint-leakage removal and held-out
validation are documented in [vulcan2d/README_v0.8.md](vulcan2d/README_v0.8.md),
with the machine-readable audit in
[analysis/v8_read_initialized_reset_summary.json](analysis/v8_read_initialized_reset_summary.json).
The measured-SET-conditioned full-cycle hand-off and its leave-one-cycle-out
audit are documented in [vulcan2d/README_v0.9.md](vulcan2d/README_v0.9.md),
with machine-readable results in
[analysis/full_cycle_validation_summary.json](analysis/full_cycle_validation_summary.json).
The protocol-conditioned HRS endpoint, model-selection audit and improved
return branch are documented in
[vulcan2d/README_v0.10.md](vulcan2d/README_v0.10.md), with results in
[analysis/full_cycle_hrs_attractor_summary.json](analysis/full_cycle_hrs_attractor_summary.json).
The effective field-assisted HRS transport refinement and its target-excluding
and chronological audits are documented in
[vulcan2d/README_v0.11.md](vulcan2d/README_v0.11.md), with results in
[analysis/full_cycle_pf_refinement_summary.json](analysis/full_cycle_pf_refinement_summary.json).
The autonomous voltage-only SET-to-RESET loop, corrected SET de-embedding,
separate SET transport envelopes and strict target-excluding validation are
documented in [vulcan2d/README_v0.12.md](vulcan2d/README_v0.12.md), with results
in [analysis/full_cycle_autonomous_summary.json](analysis/full_cycle_autonomous_summary.json).
Reproduce the validation figure:

```bash
$VULCAN_PY -m vulcan2d.calibrate
$VULCAN_PY -m vulcan2d.validate
```

## Project layout

- `vulcan2d/` — the validated Python model + `serve.py` (engine HTTP server).
- `analysis/` — data exploration, feature extraction, figures.
- `src/` — the TypeScript UI: `engine.ts` (model client), `viz/ivplot.ts` (I–V overlay),
  `viz/device3d.ts` (distributed-path 3D), `main.ts`.
- See [CLAUDE.md](CLAUDE.md) for the full architecture.
