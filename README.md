# CTBC 复现工程

本工程尝试复现论文 [CTBC: Contact-Triggered Blind Climbing for Wheeled Bipedal Robots](https://arxiv.org/abs/2509.02986) 的 Tron1 仿真实验。论文使用 Isaac Gym；本工程使用 Isaac Lab，包含接触触发、前馈和退火、条件奖励、混合地形、两阶段训练、消融开关及评估入口。

**状态：准备阶段，尚未完成论文复现。** 论文未公开的接触时序、部分奖励参数、地形和课程、训练阶段长度等有明确标注的近似；IMU offset 未实现。当前没有可用于比较论文成功率的正式训练结果。`runs/` 中的检查点和输出均为接口诊断，不是已收敛的 CTBC 策略。用户要求移除的本机训练不在本仓库中。

论文与代码的逐项对照、已验证内容与限制见 [CTBC总体复现大纲.md](CTBC总体复现大纲.md)；历史工作记录见 [复现路线.md](复现路线.md)。历史诊断日志可能包含运行机器的路径和设备名，记录不能当成论文评估数据。

## 获取完整工程

需要先安装 Git 和 [Git LFS](https://git-lfs.com/)，然后克隆本仓库及固定版本的官方依赖：

```bash
git lfs install
git clone --recurse-submodules https://github.com/natehochuncheng/CTBC-reproduction.git
cd CTBC-reproduction
git lfs pull
```

如果已经普通克隆，可运行 `git submodule update --init --recursive`。官方项目使用固定提交：

| 依赖 | 作用 | 固定提交 |
| --- | --- | --- |
| `tron1-rl-isaaclab` | 仿真模型、任务和定制 RSL-RL | `a5645b1b4798c38a6076103ee6261b06865578e2` |
| `tron1-rl-deploy-python` | 官方部署配置和预训练策略，仅用于诊断 | `56b23cb442c0a09908e17c8408c8e9c735359eab` |
| `tron1-robot-description` | Tron1 URDF、模型与网格 | `ac417d44656d3c7494a095cecd62928e777a0f3a` |

子模块均来自公开的 LimX Dynamics 官方仓库，受各自许可证约束。模型权重以 Git LFS 保存；未包含本机 Python 虚拟环境、已安装依赖或缓存。

## 环境和基本检查

此前验证环境为 Windows、Python 3.11、PyTorch 2.7.0+cu128、Isaac Sim 5.1 和 Isaac Lab 2.3.1。另需项目实际使用的 `h5py`、`numpy`、`scipy`、`gymnasium`、`trimesh`、`onnxruntime` 等 Python 依赖。Isaac Sim 与 Isaac Lab 的安装及硬件要求请参照 [Isaac Lab 官方文档](https://isaac-sim.github.io/IsaacLab/v2.3.1/)。在另一台机器上应重新验证驱动、CUDA、依赖和模型加载；原日志中的本机绝对路径不能直接用于新机器。

本地运行纯逻辑测试，不启动正式训练：

```bash
python -m unittest -v test_ctbc_core test_ctbc_action_mixer test_ctbc_conditional_rewards test_ctbc_gym_wrapper test_training_adapter test_ctbc_actuation_delay test_ctbc_eval_metrics
```

`smoke_ctbc_ablations.py` 可进行小规模仿真接口检查，不更新 PPO 策略。`evaluate_ctbc_stairs.py` 提供逐台阶高度的评估入口；成功距离、时长、踏面宽度等需要显式配置，其定义尚未被论文作者确认。运行仿真前应留意可用显存。

训练入口是 `train_ctbc_integration_smoke.py`。其中 `--experiment` 必须显式指定前馈幅值和退火长度；`--variant` 区分完整方法及三组消融。正式实验应先统一并记录未公开参数、确认服务器环境和评估协议，再从随机初始化启动；不要把诊断检查点当作论文基线。
