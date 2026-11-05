# 可达工作空间的分区覆盖估计

[项目分析](../../PROJECT_ANALYSIS_CN.md) · [私有输入](../../docs/ASSETS.md)

该模块在正常关节工作范围内采样碰撞可行构型，以 TCP 位置体素和姿态分区建立有限参考集合，再选择拥有收拢零位到目标可行路径的目标库。位置与姿态覆盖分别统计，不能等同于连续六维可达空间体积。

```bash
python -m experiments.workspace90.build \
  --output data/my_workspace90.json --coverage 0.90 \
  --reference-samples 24000 --max-samples 60000 --voxel-m 0.08
```

需要完整私有资产、MuJoCo、PyTorch 和正常工作限位配置。输出的目标库与 `.scene.xml` 包含资产派生信息，均留在本地。构建目标库本身不训练策略。

`profile.py` 把已有 profile 应用到环境；Flat/Rough 的 profile 包含实验输入路径，发布包不附带。重新生成目标库后应记录随机种子、分区尺度、碰撞设置及文件指纹，并对新策略独立验证。
