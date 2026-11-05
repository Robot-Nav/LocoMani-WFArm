# Rough：地形特权价值网络实验

[项目说明](../../README_CN.md) · [90% 工作空间配置](WORKSPACE90.md)

Rough 通过独立 `WF-ARM-TBOT-Rough` 任务训练轻度起伏、短坡和低平台。Actor 保持 273 维观测、23 维动作与 50 Hz 控制，Critic 使用基础 122 维物理状态及 35 维高度采样。地形扫描不进入部署 Actor。

优化在分支 PPO 与 KL 保护基础上加入平地行为保持及速度估计监督。课程依据指令跟踪、行进效果和失败情况调整，不规定手工步态。`--workspace90` 使用扩展目标库及对应奖励配置。

## 输入条件

本入口从冻结基线恢复精确环境和策略设置。请按[资产说明](../../docs/ASSETS.md)提供完整 `original6500` 输入包，设置 `WF_BASELINE_DIR`。源码发布不携带权重、目标库、精确历史参数、地形文件和验收报告。

```bash
python scripts/verify_wf_baseline.py
python experiments/rough/train.py --num-envs 64 --iterations 1000 --headless
```

先完成兼容环境与有限预算的运行验证，再扩大并行规模。独立评估入口为 `experiments/rough/evaluate.py`，需传入自己训练的模型及要求的参数。历史训练状态与性能不作为当前发布版本的结论。
