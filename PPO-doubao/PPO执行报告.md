
# PPO算法执行报告

## 1. 实验设置

### 1.1 环境
- 环境名称: LunarLander-v3
- 任务类型: 离散控制
- 状态维度: 8
- 动作维度: 4

### 1.2 算法参数
- 最大回合数: 2000
- 折扣因子(Gamma): 0.99
- GAE参数(Lambda): 0.95
- Actor学习率: 0.00025
- Critic学习率: 0.00075
- PPO裁剪系数(Eps Clip): 0.2
- 更新轮数(K Epochs): 10
- 更新间隔步数: 2048
- 批量大小: 64
- 隐藏层大小: 128

## 2. 训练结果

### 2.1 评测指标
- 实际执行回合数: 1989
- 最后10回合平均奖励: 210.13
- 训练状态: 已收敛

### 2.2 训练曲线
训练曲线已保存为:
- ppo_training_final.png (最终完整曲线)

### 2.3 模型文件
模型权重已保存为:
- ppo_actor_lunarlander.pth (Actor网络权重)
- ppo_critic_lunarlander.pth (Critic网络权重)

## 3. 算法说明

PPO(Proximal Policy Optimization)是一种强化学习算法，其核心思想是:
1. 使用Actor-Critic架构，分别学习策略和价值函数
2. 通过重要性采样重用旧样本，提高样本效率
3. 使用clip机制限制策略更新幅度，保证训练稳定性
4. 使用GAE(Generalized Advantage Estimation)计算优势函数，降低方差

## 4. 运行环境
- Python版本: 3.9+
- 依赖库: torch, gymnasium[box2d], numpy, matplotlib
- 运行设备: CPU
    