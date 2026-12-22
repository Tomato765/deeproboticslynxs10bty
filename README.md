# DeepRobotics Lynx S10 — V19 低速响应与盲走越障策略

> 对应云深处开发者社区 **[【开源悬赏1】山猫 S10 响应低速运动指令](https://developer.deeprobotics.cn/community/t/1-20-000-s10/336)**  
> 权重接口：`(obs[1,57], h_in[1,1,128]) → (actions[1,16], h_out[1,1,128])`｜`1.31 MB`｜单核耗时 `~0.19 ms/step`｜左右等变误差 `0.00e+00`

---

## 一、模型架构与核心思路

在冻结原厂 57 维基础策略 MLP 的基础上，引入轻量等变 GRU-128 残差网络：

![V19 控制架构](assets/v19_architecture_control_flow.png)

- **地形感知与动态步态调整**：仅依赖本体关节与 IMU 历史实时估计整体粗糙度 `tp0` 与四足相对地面高差 `foot_h`；`tp0` 经有界凹曲线 FiLM 乘法调制步态隐状态 `z`（起伏自适应高抬腿，出障碍后回落），`foot_h` 直接注入主干各层以补偿单腿局部高差。
- **代价驱动步频**：对比静态保持代价 `C_hold` 与迈步代价 `C_step` 自动输出门控 `α`，调节 `h_t = (1-α)h_{t-1} + αh'`，实现零指令静站不踏步、`vx` 低速纯轮滑、`vy/wz` 低速自适应步频与复杂地形自动降频。
- **精确左右镜像等变与符号一致融合**：双分支并行处理原观测与镜像观测，结构保证 `0.00e+00` 等变误差（修正原厂机身左偏重心导致的坡道不对称），中高速段采用符号一致融合以消除相位抵消、实现三轴全程单调对称跟踪。

---

## 二、仿真性能展示（1000 Hz CPU MuJoCo）

### 2.1 核心指标对比

![核心指标综合对比](assets/official_metrics_bar_comparison.png)

### 2.2 三轴热启动速度跟踪曲线

![三轴热启动速度跟踪曲线](assets/vel_tracking_sweep.png)

### 2.3 `0.05` 阶跃指令瞬态响应

![0.05 阶跃指令 1s 滑窗响应](assets/step_response_005_1s_window.png)

### 2.4 平地 `0.05` 稳态三轴测试（`1.0×` 原速）

- **X 轴 `vx = +0.05 m/s`（纯轮滑）**
  ![平地 vx=+0.05 稳态](assets/flat_vx_005.gif)
- **Y 轴 `vy = +0.05 m/s`**
  ![平地 vy=+0.05 稳态](assets/flat_vy_005.gif)
- **Yaw 轴 `wz = +0.05 rad/s`**
  ![平地 wz=+0.05 稳态](assets/flat_wz_005.gif)

### 2.5 复杂地形切换：抬腿高度与地形预测输出（`1.0×` 原速）

#### 平地 → 小波浪（`D/5`, 18.9 mm）→ 平地（`vy = +0.05 m/s`，含实时地形头输出）

![平地-小波浪-平地动图](assets/terrain_trans_d5.gif)

![平地-小波浪-平地曲线](assets/terrain_trans_d5.png)

#### 平地 → 大波浪（`D/3`, 54.0 mm）→ 平地（`vy = +0.05 m/s`，含实时地形头输出）

![平地-大波浪-平地动图](assets/terrain_trans_d3.gif)

![平地-大波浪-平地曲线](assets/terrain_trans_d3.png)

#### 平地 → `4 cm` 垂直台阶（`+Y`）→ 平地

![平地-4cm台阶+Y动图](assets/terrain_trans_step4cm.gif)

![平地-4cm台阶+Y曲线](assets/terrain_trans_step4cm.png)

#### 平地 → `4 cm` 垂直台阶（`-Y`）→ 平地

![平地-4cm台阶-Y动图](assets/terrain_trans_step4cm_neg.gif)

![平地-4cm台阶-Y曲线](assets/terrain_trans_step4cm_neg.png)

#### 同速小波浪 `D/5` 对比（`vy = +0.34 m/s`，原厂 vs V19）

![0.34同速小波浪原厂vsV19对比动图](assets/d5_vy034_off_vs_v19.gif)

---

## 三、量化指标汇总

| 测试工况（1000 Hz CPU） | 官方原厂 `policy.onnx` | **V19 `policy_v19_p3r23_final.onnx`** |
| :--- | :--- | :--- |
| **`flat_zero`** `[0, 0, 0]` | `v=(-0.017, 0, -0.005)`, `t2=169.6` | **`v=(+0.002, 0, 0)`, `t2=66.6` (-61%)** |
| **`flat_vx+`** `[+0.05, 0, 0]` | `v=+0.011`, `t2=166.1` | **`v=+0.059`, 纯轮滑, `dyaw=-0.2°`, `t2=62.3` (-62%)** |
| **`flat_vy±`** `[0, ±0.05, 0]` | `v=0.000`, `t2=165.2` | **`v=+0.049 / -0.056`, `dyaw=-1.3°/+0.4°`, `F/H=1.33`, `t2=134.4` (-19%)** |
| **`flat_wz±`** `[0, 0, ±0.05]` | `v=-0.006`, `t2=178.6` | **`v=+0.058 / -0.067`, `dXY=3.8/6.3 cm`, `t2=151.3` (-15%)** |
| **直行/横移偏航漂移** (`7 s`) | `vx/vy` 死区或显著偏航 | **`flat_vx+ -0.2°`｜`flat_vy+ -1.3°`｜`flat_vy- +0.4°`｜`D/3 vy+ -0.5°`** |
| **中高速 `vy / wz` 单调性** | `vy≤0.2` / `wz≤0.4` 死区 | **`vy 0.04~0.60`、`wz 0.05~1.50` 全程单调对称** |
| **`track_+Y`**（官方赛道 `vx=0.8`） | `dy=+10.79 m`, `t2=246.7`, `LR_asym=0.103` | **`dy=+11.31 m`, `t2=149.6` (-39%), `LR_asym=0.034` (3.0×)** |
| **同速越障对比** (`vy=+0.34`, `D/5 / D/3 / 4cm`) | 全部 `BLOCKED`（`t2=649 / 622 / 746`） | **全部 `PASS_FULL`（`10.6 / 9.6 / 9.6 s`, `t2=514 / 583 / 481`）** |
| **D/3 (54 mm) 7 角度 21 项** | `0/21` | **`21/21`（0 摔倒，`CrP95=23.3–81.6 mm`）** |
| **`1/3 D (54 mm)` 垂直台阶** | 无法移动 | **`PASS_FULL`（`25.9 s`, `maxTilt=8.2°`）** |
| **左右等变误差 / 单核耗时** | `3.51` / `0.016 ms` | **`0.00e+00` / `0.19 ms` (<1% 预算)** |

---

## 四、仓库结构与快速复现

```text
├── README.md
├── assets/                                   # 架构图、基准图、1.0× 动图与 benchmark_metrics.json
├── sdk_deploy_integration/                   # DeepRoboticsLab/sdk_deploy C++ 2 输入 GRU 兼容补丁
├── weights/                                  # policy_v19_p3r23_final.{onnx,pt} 与 SHA256SUMS.txt
├── videos/                                   # v19_p3r23_final_multiterrain_demo.mp4 (12 片段)
└── scripts/                                  # 最终版训练入口、审计脚本与图表/动图生成脚本
```

```bash
# 环境依赖
pip install "numpy<2.0" mujoco==3.4.0 onnxruntime==1.23.2 opencv-python matplotlib pillow

# 1) 契约与全维度 1000 Hz CPU 验收
python3 scripts/verify_onnx_contract.py
python3 scripts/audit_v19_p3r21_11gates.py weights/ckpt_v19_p3r23_final.pt weights/policy_v19_p3r23_final.onnx
python3 scripts/eval_step_block_d3.py weights/policy_v19_p3r23_final.onnx

# 2) 复现全部图表与 1.0× 动图
python3 scripts/gen_fig1_architecture.py
python3 scripts/gen_fig2_3_5_benchmarks.py weights/policy_v19_p3r23_final.onnx assets V19 25.1s
MUJOCO_GL=egl python3 scripts/gen_fig4_terrain_transitions_and_gifs.py weights/ckpt_v19_p3r23_final.pt assets V19 all

# 3) GPU 训练入口（MuJoCo Warp, CUDA 12.x, >= 8 GB VRAM）
python3 -u scripts/train_s10_v19_p3r23_film_ytrack_ppo.py
```

### `sdk_deploy` 集成
观测 57 维、PD 增益与动作缩放与原厂完全一致；在 `DeepRoboticsLab/sdk_deploy` 的 C++ `policy_runner` 中加入约 25 行向后兼容代码即可同时支持原厂 1 输入 MLP 与 V19 2 输入 GRU，详见 [`sdk_deploy_integration/README_SDK_DEPLOY_GRU.md`](sdk_deploy_integration/README_SDK_DEPLOY_GRU.md)。

---

## 五、已知局限与后续改进方向

- **高 `vy` 步态与跟踪稳定性**：当 `|vy| > 0.345 m/s` 切至原厂高速侧移分支后，步态舒展度不如低中速纯 GRU 段，且速度跟踪存在一定波动。
- **冷启动起步略慢**：从静止触发低速 `vy / wz` 首步迈出存在约 `1.1–1.4 s` 启动响应时间。
- **地形估计器恢复略慢**：由波浪/台阶等障碍区回到平地后，地形粗糙度估计与抬腿高度需约 `2–3` 个步态周期平稳回落。
