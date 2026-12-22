# `DeepRoboticsLab/sdk_deploy` C++ 2-Input GRU ONNX 兼容接入指南

V19 策略导出为标准的 ONNX opset 17 计算图（`1,311,338 bytes`），**57 维观测向量顺序/缩放、16 维动作顺序/缩放、PD 增益与力矩限幅与官方 `S10_sdk_deploy` 完全一致**，唯一差异是显式携带 128 维 GRU 隐状态张量：

| 端口 | 名称 | Shape | 类型 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| Input 0 | `obs` | `[1, 57]` | `float32` | 与原厂 `policy.onnx` 100% 相同的 57 维本体观测 |
| Input 1 | `h_in` | `[1, 1, 128]` | `float32` | 上一控制周期的隐状态；进入 RL 模式时全零初始化 |
| Output 0 | `actions` | `[1, 16]` | `float32` | 与原厂 100% 相同的 16 维关节目标（12 腿位控 + 4 轮速控） |
| Output 1 | `h_out` | `[1, 1, 128]` | `float32` | 写回 `h_in` 供下一 50 Hz 周期使用 |

- **单线程 CPU 实测耗时**（ONNX Runtime `CPUExecutionProvider`，`intra_op_num_threads=1`）：**`~0.19 ms/step`**（仅占 50 Hz = 20 ms 周期的 **`< 1.0%`**），x86 Sim2Sim 与 ARM64 实机均可轻松实时运行。

---

## 向后兼容 C++ 改动示例（~25 行，自动兼容 1 输入原厂 MLP 与 2 输入 V19 GRU）

在 `src/S10_sdk_deploy/run_policy/` 对应的 ONNX 推理类（如 `S10PolicyRunner`）中按如下方式扩展即可：

### 1. 成员变量与构造初始化（自动检测输入数量，兼容各版本 ONNX Runtime）

```cpp
// Header members
bool is_recurrent_ = false;
int64_t hidden_dim_ = 128;
std::vector<float> h_in_;
std::array<int64_t, 3> h_shape_{1, 1, 128};

// Inside constructor after creating Ort::Session session_
is_recurrent_ = (session_.GetInputCount() >= 2 && session_.GetOutputCount() >= 2);
if (is_recurrent_) {
  auto h_info = session_.GetInputTypeInfo(1).GetTensorTypeAndShapeInfo();
  auto dims = h_info.GetShape();
  hidden_dim_ = (dims.size() >= 3 && dims[2] > 0) ? dims[2] : 128;
  h_shape_ = {1, 1, hidden_dim_};
  h_in_.assign(static_cast<size_t>(hidden_dim_), 0.0f);
}
```

### 2. 进入 RL 控制状态时重置隐状态（`OnEnter()`）

```cpp
void OnEnter() {
  // ... existing last_action_ reset ...
  if (is_recurrent_) {
    std::fill(h_in_.begin(), h_in_.end(), 0.0f);
  }
}
```

### 3. 50 Hz 推理循环（`GetRobotAction()`）

```cpp
Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
std::array<int64_t, 2> obs_shape{1, 57};
Ort::Value obs_tensor = Ort::Value::CreateTensor<float>(
    mem_info, obs_vec_.data(), obs_vec_.size(), obs_shape.data(), obs_shape.size());

if (!is_recurrent_) {
  // 原厂 1 输入 MLP 路径（完全不变）
} else {
  // V19 2 输入 GRU 路径（obs + h_in -> actions + h_out）
  static constexpr const char* kInNames[2]  = {"obs", "h_in"};
  static constexpr const char* kOutNames[2] = {"actions", "h_out"};
  Ort::Value h_tensor = Ort::Value::CreateTensor<float>(
      mem_info, h_in_.data(), h_in_.size(), h_shape_.data(), h_shape_.size());
  std::array<Ort::Value, 2> in_tensors{std::move(obs_tensor), std::move(h_tensor)};
  auto outputs = session_.Run(Ort::RunOptions{nullptr},
                              kInNames, in_tensors.data(), 2,
                              kOutNames, 2);
  const float* act_ptr = outputs[0].GetTensorData<float>();
  const float* h_ptr   = outputs[1].GetTensorData<float>();
  std::copy(act_ptr, act_ptr + 16, action_.begin());
  std::copy(h_ptr, h_ptr + hidden_dim_, h_in_.begin());
}
```

---

## Sim2Sim & Sim2Real 核验清单

1. 将权重复制至 `src/S10_sdk_deploy/policy/policy.onnx`（最终版 `weights/policy_v19_p3r23_final.onnx`）。
2. x86 Sim2Sim 编译（Ubuntu 22.04 + ROS 2 Humble）：
   `source /opt/ros/humble/setup.bash && colcon build --packages-up-to s10_sdk_deploy --cmake-args -DBUILD_PLATFORM=x86`。
3. 双终端设置相同 `export ROS_DOMAIN_ID=1` 并 `source install/setup.bash`，分别启动 `ros2 run s10_sdk_deploy rl_deploy` 与 `python3 src/S10_sdk_deploy/interface/robot/simulation/mujoco_simulation_ros2.py`，确认：
   - 切入 RL 控制（键盘 `z` -> `c`）时 `h_in_` 已全零复位；
   - 零指令静站平稳无漂移；
   - 单轴下发 `vx=+0.05`（纯轮滑）、`vy=+0.05`（侧向迈步）、`wz=+0.05`（原地转向）均同向响应。
4. ARM64 实机部署（机载 ROS 2 Foxy）：`source /opt/ros/foxy/setup.bash && colcon build --packages-up-to s10_sdk_deploy --cmake-args -DBUILD_PLATFORM=arm`，手柄 `C` 站立 -> `A` 进入 RL，其余流程与官方 README 第 4 节完全一致。
