"""
Proximal Policy Optimization (PPO) 算法实现
用于解决 LunarLander-v3 环境的离散控制问题

作者: AI Assistant
日期: 2026-03-28
"""

# 解决 OpenMP 库冲突问题
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import time
from collections import deque

# =====================
# 超参数设置
# =====================
DEVICE = torch.device("cpu")  # 强制使用CPU
ENV_NAME = "LunarLander-v3"   # 环境名称
SEED = 42                     # 随机种子

# PPO 超参数 (已针对CPU优化)
MAX_EPISODES = 2000           # 最大训练回合数
MAX_STEPS_PER_EPISODE = 1000  # 每回合最大步数
GAMMA = 0.99                  # 折扣因子
GAE_LAMBDA = 0.95             # GAE参数
LR_ACTOR = 2.5e-4             # Actor网络学习率
LR_CRITIC = 7.5e-4            # Critic网络学习率
EPS_CLIP = 0.2                # PPO裁剪参数
K_EPOCHS = 10                 # 每次更新的迭代次数
BATCH_SIZE = 64               # 批量大小
UPDATE_INTERVAL = 2048        # 更新间隔步数 (累积多少步后更新)
HIDDEN_SIZE = 128             # 隐藏层大小

# 绘图参数
SAVE_PLOT = True              # 是否保存训练曲线图
PLOT_INTERVAL = 50            # 绘图间隔(回合)

# =====================
# Actor网络 (策略网络)
# =====================
class Actor(nn.Module):
    """
    Actor网络: 输出动作的概率分布
    输入: 状态观测值
    输出: 各动作的概率
    """
    def __init__(self, state_dim, action_dim, hidden_size=HIDDEN_SIZE):
        super(Actor, self).__init__()
        # 两层全连接网络
        self.fc1 = nn.Linear(state_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, action_dim)
        
        # 初始化权重
        nn.init.orthogonal_(self.fc1.weight, gain=np.sqrt(2))
        nn.init.orthogonal_(self.fc2.weight, gain=np.sqrt(2))
        nn.init.orthogonal_(self.fc3.weight, gain=0.01)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)
        nn.init.zeros_(self.fc3.bias)

    def forward(self, x):
        """前向传播"""
        x = F.tanh(self.fc1(x))  # 使用tanh激活函数
        x = F.tanh(self.fc2(x))
        action_probs = F.softmax(self.fc3(x), dim=-1)  # 输出动作概率
        return action_probs

# =====================
# Critic网络 (价值网络)
# =====================
class Critic(nn.Module):
    """
    Critic网络: 评估状态的价值V(s)
    输入: 状态观测值
    输出: 状态价值
    """
    def __init__(self, state_dim, hidden_size=HIDDEN_SIZE):
        super(Critic, self).__init__()
        # 两层全连接网络
        self.fc1 = nn.Linear(state_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, 1)
        
        # 初始化权重
        nn.init.orthogonal_(self.fc1.weight, gain=np.sqrt(2))
        nn.init.orthogonal_(self.fc2.weight, gain=np.sqrt(2))
        nn.init.orthogonal_(self.fc3.weight, gain=1.0)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)
        nn.init.zeros_(self.fc3.bias)

    def forward(self, x):
        """前向传播"""
        x = F.tanh(self.fc1(x))
        x = F.tanh(self.fc2(x))
        state_value = self.fc3(x)  # 输出状态价值
        return state_value

# =====================
# Replay Buffer (经验回放缓冲区)
# =====================
class ReplayBuffer:
    """
    存储和管理训练数据
    存储: 状态、动作、奖励、下一个状态、完成标志、动作概率、状态价值
    """
    def __init__(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.next_states = []
        self.dones = []
        self.log_probs = []
        self.values = []

    def store(self, state, action, reward, next_state, done, log_prob, value):
        """存储单步数据"""
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.next_states.append(next_state)
        self.dones.append(done)
        self.log_probs.append(log_prob)
        self.values.append(value)

    def clear(self):
        """清空缓冲区"""
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.next_states.clear()
        self.dones.clear()
        self.log_probs.clear()
        self.values.clear()

    def get_all(self):
        """获取所有存储的数据并转换为张量"""
        states = torch.FloatTensor(np.array(self.states)).to(DEVICE)
        actions = torch.LongTensor(np.array(self.actions)).to(DEVICE)
        rewards = torch.FloatTensor(np.array(self.rewards)).to(DEVICE)
        next_states = torch.FloatTensor(np.array(self.next_states)).to(DEVICE)
        dones = torch.FloatTensor(np.array(self.dones)).to(DEVICE)
        log_probs = torch.FloatTensor(np.array(self.log_probs)).to(DEVICE)
        values = torch.FloatTensor(np.array(self.values)).to(DEVICE)
        
        return states, actions, rewards, next_states, dones, log_probs, values

    def __len__(self):
        """返回缓冲区大小"""
        return len(self.states)

# =====================
# PPO 核心算法类
# =====================
class PPO:
    """
    PPO算法核心实现
    包含: Actor-Critic网络、训练更新逻辑
    """
    def __init__(self, state_dim, action_dim):
        # 初始化网络
        self.actor = Actor(state_dim, action_dim).to(DEVICE)
        self.critic = Critic(state_dim).to(DEVICE)
        
        # 初始化优化器
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=LR_ACTOR, eps=1e-5)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=LR_CRITIC, eps=1e-5)
        
        # 学习率调度器 (可选)
        self.actor_scheduler = optim.lr_scheduler.StepLR(self.actor_optimizer, step_size=500, gamma=0.95)
        self.critic_scheduler = optim.lr_scheduler.StepLR(self.critic_optimizer, step_size=500, gamma=0.95)

    def select_action(self, state):
        """
        根据当前状态选择动作
        返回: 动作, 对数概率, 状态价值
        """
        state = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
        
        # 获取动作概率分布
        action_probs = self.actor(state)
        dist = Categorical(action_probs)
        
        # 采样动作
        action = dist.sample()
        log_prob = dist.log_prob(action)
        
        # 获取状态价值
        value = self.critic(state)
        
        return action.item(), log_prob.item(), value.item()

    def compute_gae(self, rewards, values, dones, next_value):
        """
        计算广义优势估计(Generalized Advantage Estimation, GAE)
        返回: 优势值, 回报值
        """
        advantages = []
        gae = 0
        
        # 扩展values和dones以包含下一状态
        values_extended = torch.cat([values, next_value.unsqueeze(0)])
        dones_extended = torch.cat([dones, torch.FloatTensor([0.0]).to(DEVICE)])
        
        # 反向计算GAE
        for step in reversed(range(len(rewards))):
            # TD误差: r + γ * V(s') - V(s)
            delta = rewards[step] + GAMMA * values_extended[step + 1] * (1 - dones_extended[step]) - values_extended[step]
            # GAE = δ + γλ * GAE_next
            gae = delta + GAMMA * GAE_LAMBDA * (1 - dones_extended[step]) * gae
            advantages.insert(0, gae)
        
        advantages = torch.FloatTensor(advantages).to(DEVICE)
        # 回报值 = 优势值 + 状态价值
        returns = advantages + values
        
        return advantages, returns

    def update(self, states, actions, old_log_probs, returns, advantages):
        """
        更新Actor和Critic网络
        使用PPO-clip损失函数
        """
        # 归一化优势 (稳定训练)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        total_actor_loss = 0
        total_critic_loss = 0
        
        # K轮更新
        for _ in range(K_EPOCHS):
            # 计算当前策略的概率分布
            current_probs = self.actor(states)
            dist = Categorical(current_probs)
            current_log_probs = dist.log_prob(actions)
            entropy = dist.entropy().mean()
            
            # 计算重要性采样比率
            ratios = torch.exp(current_log_probs - old_log_probs.detach())
            
            # PPO-Clip损失
            surr1 = ratios * advantages.detach()
            surr2 = torch.clamp(ratios, 1 - EPS_CLIP, 1 + EPS_CLIP) * advantages.detach()
            actor_loss = -torch.min(surr1, surr2).mean() - 0.01 * entropy  # 添加熵正则化
            
            # Critic损失 (MSE)
            current_values = self.critic(states).squeeze()
            critic_loss = F.mse_loss(current_values, returns.detach())
            
            # 更新Actor网络
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=0.5)  # 梯度裁剪
            self.actor_optimizer.step()
            
            # 更新Critic网络
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=0.5)  # 梯度裁剪
            self.critic_optimizer.step()
            
            total_actor_loss += actor_loss.item()
            total_critic_loss += critic_loss.item()
        
        # 更新学习率
        self.actor_scheduler.step()
        self.critic_scheduler.step()
        
        # 返回平均损失
        return (total_actor_loss / K_EPOCHS, total_critic_loss / K_EPOCHS)

# =====================
# 训练函数
# =====================
def train():
    """主训练循环"""
    # 初始化环境
    env = gym.make(ENV_NAME)
    
    # 设置随机种子
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    env.reset(seed=SEED)
    
    # 获取状态和动作维度
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    print(f"="*60)
    print(f"环境: {ENV_NAME}")
    print(f"状态维度: {state_dim}")
    print(f"动作维度: {action_dim}")
    print(f"使用设备: {DEVICE}")
    print(f"="*60)
    
    # 初始化PPO agent和缓冲区
    ppo_agent = PPO(state_dim, action_dim)
    buffer = ReplayBuffer()
    
    # 记录训练数据
    episode_rewards = []
    episode_lengths = []
    actor_losses = []
    critic_losses = []
    recent_rewards = deque(maxlen=10)  # 记录最近10回合的奖励
    
    start_time = time.time()
    total_steps = 0
    
    # 训练循环
    for episode in range(1, MAX_EPISODES + 1):
        state, _ = env.reset()
        episode_reward = 0
        episode_steps = 0
        episode_actor_loss = 0
        episode_critic_loss = 0
        update_count = 0
        
        # 单回合循环
        for step in range(MAX_STEPS_PER_EPISODE):
            # 选择动作
            action, log_prob, value = ppo_agent.select_action(state)
            
            # 执行动作
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # 存储到缓冲区
            buffer.store(state, action, reward, next_state, done, log_prob, value)
            
            episode_reward += reward
            episode_steps += 1
            total_steps += 1
            
            # 更新状态
            state = next_state
            
            # 达到更新间隔时进行更新
            if len(buffer) >= UPDATE_INTERVAL:
                # 获取所有数据
                states, actions, rewards, next_states, dones, log_probs, values = buffer.get_all()
                
                # 计算下一状态的价值
                with torch.no_grad():
                    next_value = ppo_agent.critic(next_states[-1].unsqueeze(0)).squeeze()
                
                # 计算GAE和回报
                advantages, returns = ppo_agent.compute_gae(rewards, values, dones, next_value)
                
                # 更新网络
                actor_loss, critic_loss = ppo_agent.update(states, actions, log_probs, returns, advantages)
                
                episode_actor_loss += actor_loss
                episode_critic_loss += critic_loss
                update_count += 1
                
                # 清空缓冲区
                buffer.clear()
            
            if done:
                break
        
        # 记录数据
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_steps)
        recent_rewards.append(episode_reward)
        
        if update_count > 0:
            actor_losses.append(episode_actor_loss / update_count)
            critic_losses.append(episode_critic_loss / update_count)
        else:
            # 如果本回合没有更新,使用上一次的损失值或0
            actor_losses.append(actor_losses[-1] if actor_losses else 0)
            critic_losses.append(critic_losses[-1] if critic_losses else 0)
        
        # 打印训练信息
        if episode % 10 == 0:
            elapsed_time = time.time() - start_time
            avg_reward_10 = np.mean(recent_rewards)
            current_actor_lr = ppo_agent.actor_optimizer.param_groups[0]['lr']
            
            print(f"Episode: {episode:4d} | "
                  f"Reward: {episode_reward:8.2f} | "
                  f"Avg10: {avg_reward_10:8.2f} | "
                  f"Steps: {episode_steps:4d} | "
                  f"TotalSteps: {total_steps:6d} | "
                  f"ActorLoss: {actor_losses[-1]:.4f} | "
                  f"CriticLoss: {critic_losses[-1]:.4f} | "
                  f"Time: {elapsed_time:.1f}s")
        
        # 定期绘图
        if episode % PLOT_INTERVAL == 0 and SAVE_PLOT:
            plot_training(episode_rewards, actor_losses, critic_losses, episode)
        
        # 提前停止条件 (LunarLander-v2通常在200分以上视为解决)
        if np.mean(recent_rewards) >= 200 and episode >= 10:
            print(f"\n环境已解决! 最近10回合平均奖励: {np.mean(recent_rewards):.2f}")
            break
    
    # 训练结束
    total_time = time.time() - start_time
    print(f"\n训练完成! 总时间: {total_time:.1f}秒")
    print(f"总回合数: {episode}, 总步数: {total_steps}")
    
    # 输出最后10回合的平均奖励
    final_avg_reward = np.mean(recent_rewards)
    print(f"最后10回合平均奖励: {final_avg_reward:.2f}")
    
    # 保存最终的训练曲线图
    if SAVE_PLOT:
        plot_training(episode_rewards, actor_losses, critic_losses, episode, final=True)
    
    # 保存模型
    torch.save(ppo_agent.actor.state_dict(), "ppo_actor_lunarlander.pth")
    torch.save(ppo_agent.critic.state_dict(), "ppo_critic_lunarlander.pth")
    print("模型已保存!")
    
    env.close()
    return episode_rewards, actor_losses, critic_losses, final_avg_reward

# =====================
# 绘图函数
# =====================
def plot_training(rewards, actor_losses, critic_losses, episode, final=False):
    """绘制训练曲线并保存"""
    fig, axes = plt.subplots(3, 1, figsize=(12, 15))
    fig.suptitle(f'PPO Training on LunarLander-v2 (Episode {episode})', fontsize=16, y=0.95)
    
    # 计算滑动平均奖励
    window_size = 10
    if len(rewards) >= window_size:
        smoothed_rewards = np.convolve(rewards, np.ones(window_size)/window_size, mode='valid')
        axes[0].plot(smoothed_rewards, label=f'{window_size}-episode moving average', linewidth=2)
    axes[0].plot(rewards, alpha=0.3, label='Raw reward')
    axes[0].set_ylabel('Episode Reward')
    axes[0].set_xlabel('Episode')
    axes[0].legend()
    axes[0].grid(True)
    axes[0].set_title('Training Rewards')
    
    # Actor损失
    axes[1].plot(actor_losses, label='Actor Loss', color='orange', linewidth=1)
    axes[1].set_ylabel('Actor Loss')
    axes[1].set_xlabel('Episode')
    axes[1].legend()
    axes[1].grid(True)
    axes[1].set_title('Actor Network Loss')
    
    # Critic损失
    axes[2].plot(critic_losses, label='Critic Loss', color='green', linewidth=1)
    axes[2].set_ylabel('Critic Loss')
    axes[2].set_xlabel('Episode')
    axes[2].legend()
    axes[2].grid(True)
    axes[2].set_title('Critic Network Loss')
    
    plt.tight_layout()
    
    # 保存图片
    if final:
        filename = 'ppo_training_final.png'
    else:
        filename = f'ppo_training_episode_{episode}.png'
    
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"训练曲线已保存至: {filename}")

# =====================
# 生成执行报告
# =====================
def generate_report(final_avg_reward, total_episodes):
    """生成执行报告"""
    report_content = """
# PPO算法执行报告

## 1. 实验设置

### 1.1 环境
- 环境名称: LunarLander-v3
- 任务类型: 离散控制
- 状态维度: 8
- 动作维度: 4

### 1.2 算法参数
- 最大回合数: {max_episodes}
- 折扣因子(Gamma): {gamma}
- GAE参数(Lambda): {gae_lambda}
- Actor学习率: {lr_actor}
- Critic学习率: {lr_critic}
- PPO裁剪系数(Eps Clip): {eps_clip}
- 更新轮数(K Epochs): {k_epochs}
- 更新间隔步数: {update_interval}
- 批量大小: {batch_size}
- 隐藏层大小: {hidden_size}

## 2. 训练结果

### 2.1 评测指标
- 实际执行回合数: {total_episodes}
- 最后10回合平均奖励: {final_avg_reward:.2f}
- 训练状态: {status}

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
    """.format(
        max_episodes=MAX_EPISODES,
        gamma=GAMMA,
        gae_lambda=GAE_LAMBDA,
        lr_actor=LR_ACTOR,
        lr_critic=LR_CRITIC,
        eps_clip=EPS_CLIP,
        k_epochs=K_EPOCHS,
        update_interval=UPDATE_INTERVAL,
        batch_size=BATCH_SIZE,
        hidden_size=HIDDEN_SIZE,
        total_episodes=total_episodes,
        final_avg_reward=final_avg_reward,
        status="已收敛" if final_avg_reward >= 200 else "训练完成(未达到收敛标准)"
    )
    
    with open("PPO执行报告.md", "w", encoding="utf-8") as f:
        f.write(report_content)
    
    print("执行报告已生成: PPO执行报告.md")

# =====================
# 主函数
# =====================
if __name__ == "__main__":
    print("="*60)
    print("PPO算法训练开始 - LunarLander-v3")
    print("="*60)
    
    # 开始训练
    rewards, actor_losses, critic_losses, final_avg_reward = train()
    
    # 生成报告
    generate_report(final_avg_reward, len(rewards))
    
    print("\n" + "="*60)
    print("所有任务已完成!")
    print("="*60)
