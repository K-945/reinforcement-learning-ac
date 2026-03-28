#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
PPO (Proximal Policy Optimization) 算法完整实现
环境: LunarLander-v3
作者: AI Assistant
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import gymnasium as gym
import matplotlib.pyplot as plt
from collections import deque
import time


# ============================================================================
# 超参数配置
# ============================================================================
class Config:
    """PPO 超参数配置类"""
    # 环境参数
    ENV_NAME = "LunarLander-v3"
    
    # 网络结构
    HIDDEN_DIM = 128          # 隐藏层维度
    NUM_HIDDEN_LAYERS = 2     # 隐藏层数量
    
    # PPO 核心参数
    GAMMA = 0.99              # 折扣因子
    GAE_LAMBDA = 0.95         # GAE lambda 参数
    CLIP_EPSILON = 0.2        # PPO 裁剪参数
    ENTROPY_COEF = 0.01       # 熵正则化系数
    VALUE_COEF = 0.5          # 价值损失系数
    
    # 训练参数
    LEARNING_RATE = 3e-4      # 学习率
    BATCH_SIZE = 64           # 批大小
    N_EPOCHS = 10             # 每次更新的 epoch 数
    N_STEPS = 2048            # 每次收集的步数
    
    # 训练控制
    MAX_EPISODES = 1000       # 最大回合数
    MAX_TIMESTEPS = 500000    # 最大时间步数
    SOLVE_REWARD = 200        # 解决环境的奖励阈值
    
    # 设备
    DEVICE = "cpu"            # 强制使用 CPU


# ============================================================================
# Actor 网络 (策略网络)
# ============================================================================
class ActorNetwork(nn.Module):
    """
    Actor 网络用于输出动作概率分布
    输入: 状态 (state_dim)
    输出: 动作概率 (action_dim)
    """
    def __init__(self, state_dim, action_dim, hidden_dim):
        super(ActorNetwork, self).__init__()
        
        # 构建网络层
        layers = []
        input_dim = state_dim
        
        for _ in range(Config.NUM_HIDDEN_LAYERS):
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.Tanh())  # Tanh 激活函数在强化学习中表现稳定
            input_dim = hidden_dim
        
        # 输出层
        layers.append(nn.Linear(hidden_dim, action_dim))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, state):
        """前向传播，返回动作 logits"""
        return self.network(state)
    
    def get_action_probs(self, state):
        """获取动作概率分布"""
        logits = self.forward(state)
        probs = torch.softmax(logits, dim=-1)
        return probs
    
    def get_action(self, state):
        """
        根据当前策略采样动作
        返回: 动作, 动作概率的对数, 熵
        """
        probs = self.get_action_probs(state)
        dist = Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy


# ============================================================================
# Critic 网络 (价值网络)
# ============================================================================
class CriticNetwork(nn.Module):
    """
    Critic 网络用于估计状态价值 V(s)
    输入: 状态 (state_dim)
    输出: 状态价值 (标量)
    """
    def __init__(self, state_dim, hidden_dim):
        super(CriticNetwork, self).__init__()
        
        # 构建网络层
        layers = []
        input_dim = state_dim
        
        for _ in range(Config.NUM_HIDDEN_LAYERS):
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.Tanh())
            input_dim = hidden_dim
        
        # 输出层 (输出单个价值)
        layers.append(nn.Linear(hidden_dim, 1))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, state):
        """前向传播，返回状态价值估计"""
        return self.network(state).squeeze(-1)


# ============================================================================
# 经验回放缓冲区
# ============================================================================
class ReplayBuffer:
    """
    用于存储和采样训练数据
    PPO 使用 on-policy 方式，每个 epoch 后清空缓冲区
    """
    def __init__(self, buffer_size):
        self.buffer_size = buffer_size
        self.states = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.log_probs = []
        self.values = []
    
    def store(self, state, action, reward, done, log_prob, value):
        """存储一步经验"""
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.dones.append(done)
        self.log_probs.append(log_prob)
        self.values.append(value)
    
    def clear(self):
        """清空缓冲区"""
        self.states = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.log_probs = []
        self.values = []
    
    def get_all(self):
        """获取所有数据"""
        return (
            np.array(self.states),
            np.array(self.actions),
            np.array(self.rewards),
            np.array(self.dones),
            np.array(self.log_probs),
            np.array(self.values)
        )
    
    def __len__(self):
        return len(self.states)


# ============================================================================
# PPO 核心算法类
# ============================================================================
class PPO:
    """
    PPO (Proximal Policy Optimization) 算法实现
    
    核心思想:
    1. 使用重要性采样比率进行策略更新
    2. 通过裁剪目标函数限制策略更新幅度
    3. 使用 GAE (Generalized Advantage Estimation) 计算优势函数
    """
    
    def __init__(self, state_dim, action_dim, config):
        self.config = config
        self.device = torch.device(config.DEVICE)
        
        # 初始化网络
        self.actor = ActorNetwork(state_dim, action_dim, config.HIDDEN_DIM).to(self.device)
        self.critic = CriticNetwork(state_dim, config.HIDDEN_DIM).to(self.device)
        
        # 优化器
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=config.LEARNING_RATE)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=config.LEARNING_RATE)
        
        # 经验缓冲区
        self.buffer = ReplayBuffer(config.N_STEPS)
        
        # 训练统计
        self.training_step = 0
    
    def select_action(self, state):
        """
        根据当前策略选择动作
        """
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            
            # 获取动作和价值
            action, log_prob, entropy = self.actor.get_action(state_tensor)
            value = self.critic(state_tensor)
            
            return (
                action.item(),
                log_prob.item(),
                value.item()
            )
    
    def compute_gae(self, rewards, dones, values, next_value):
        """
        计算 Generalized Advantage Estimation (GAE)
        
        GAE 公式:
        A_t = δ_t + (γλ)δ_{t+1} + ... + (γλ)^{T-t+1}δ_{T-1}
        其中 δ_t = r_t + γV(s_{t+1}) - V(s_t)
        """
        advantages = []
        gae = 0
        
        # 从后向前计算 GAE
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_val = next_value
            else:
                next_val = values[t + 1]
            
            # TD 误差
            delta = rewards[t] + self.config.GAMMA * next_val * (1 - dones[t]) - values[t]
            
            # GAE 累积
            gae = delta + self.config.GAMMA * self.config.GAE_LAMBDA * (1 - dones[t]) * gae
            advantages.insert(0, gae)
        
        advantages = np.array(advantages)
        
        # 计算回报 (returns)
        returns = advantages + np.array(values)
        
        return advantages, returns
    
    def update(self, next_value):
        """
        执行 PPO 策略更新
        
        步骤:
        1. 计算 GAE 和回报
        2. 将数据转换为张量
        3. 进行多轮 mini-batch 更新
        4. 计算并返回损失
        """
        # 获取缓冲区数据
        states, actions, rewards, dones, old_log_probs, values = self.buffer.get_all()
        
        # 计算 GAE
        advantages, returns = self.compute_gae(rewards, dones, values, next_value)
        
        # 转换为张量
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        old_log_probs = torch.FloatTensor(old_log_probs).to(self.device)
        advantages = torch.FloatTensor(advantages).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)
        
        # 优势函数标准化 (提高训练稳定性)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        num_updates = 0
        
        # 多轮更新
        for _ in range(self.config.N_EPOCHS):
            # 生成随机索引
            indices = np.arange(len(states))
            np.random.shuffle(indices)
            
            # Mini-batch 更新
            for start in range(0, len(states), self.config.BATCH_SIZE):
                end = start + self.config.BATCH_SIZE
                batch_indices = indices[start:end]
                
                # 获取 mini-batch 数据
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                
                # ========================================
                # 计算新的动作概率
                # ========================================
                probs = self.actor.get_action_probs(batch_states)
                dist = Categorical(probs)
                new_log_probs = dist.log_prob(batch_actions)
                entropy = dist.entropy().mean()
                
                # ========================================
                # PPO 裁剪目标函数
                # ========================================
                # 重要性采样比率
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                
                # 裁剪前后的目标
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.config.CLIP_EPSILON, 
                                   1 + self.config.CLIP_EPSILON) * batch_advantages
                
                # 策略损失 (取负值因为我们要最大化目标)
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # ========================================
                # 价值函数损失
                # ========================================
                value_pred = self.critic(batch_states)
                value_loss = nn.MSELoss()(value_pred, batch_returns)
                
                # ========================================
                # 总损失
                # ========================================
                loss = (policy_loss + 
                       self.config.VALUE_COEF * value_loss - 
                       self.config.ENTROPY_COEF * entropy)
                
                # ========================================
                # 反向传播
                # ========================================
                self.actor_optimizer.zero_grad()
                self.critic_optimizer.zero_grad()
                loss.backward()
                
                # 梯度裁剪 (防止梯度爆炸)
                nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                
                self.actor_optimizer.step()
                self.critic_optimizer.step()
                
                # 记录损失
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.item()
                num_updates += 1
        
        # 清空缓冲区
        self.buffer.clear()
        
        # 返回平均损失
        return {
            'policy_loss': total_policy_loss / num_updates,
            'value_loss': total_value_loss / num_updates,
            'entropy': total_entropy / num_updates
        }
    
    def save(self, path):
        """保存模型"""
        torch.save({
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict()
        }, path)
    
    def load(self, path):
        """加载模型"""
        checkpoint = torch.load(path)
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])


# ============================================================================
# 训练函数
# ============================================================================
def train():
    """
    主训练函数
    """
    print("=" * 60)
    print("PPO 算法训练 - LunarLander-v2")
    print("=" * 60)
    print(f"设备: {Config.DEVICE}")
    print(f"学习率: {Config.LEARNING_RATE}")
    print(f"批大小: {Config.BATCH_SIZE}")
    print(f"更新轮数: {Config.N_EPOCHS}")
    print(f"收集步数: {Config.N_STEPS}")
    print("=" * 60)
    
    # 创建环境
    env = gym.make(Config.ENV_NAME)
    
    # 获取状态和动作维度
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    print(f"状态维度: {state_dim}")
    print(f"动作维度: {action_dim}")
    print("=" * 60)
    
    # 初始化 PPO 智能体
    agent = PPO(state_dim, action_dim, Config)
    
    # 训练统计
    episode_rewards = []
    episode_lengths = []
    losses = {'policy_loss': [], 'value_loss': [], 'entropy': []}
    
    # 当前回合统计
    state, _ = env.reset()
    episode_reward = 0
    episode_length = 0
    episode_count = 0
    total_steps = 0
    
    # 最近奖励队列 (用于计算移动平均)
    recent_rewards = deque(maxlen=10)
    
    # 训练开始时间
    start_time = time.time()
    
    print("\n开始训练...")
    print("-" * 60)
    
    # ========================================
    # 主训练循环
    # ========================================
    while total_steps < Config.MAX_TIMESTEPS and episode_count < Config.MAX_EPISODES:
        
        # 收集经验
        for _ in range(Config.N_STEPS):
            # 选择动作
            action, log_prob, value = agent.select_action(state)
            
            # 执行动作
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # 存储经验
            agent.buffer.store(state, action, reward, done, log_prob, value)
            
            # 更新统计
            episode_reward += reward
            episode_length += 1
            total_steps += 1
            state = next_state
            
            # 回合结束
            if done:
                episode_rewards.append(episode_reward)
                episode_lengths.append(episode_length)
                recent_rewards.append(episode_reward)
                episode_count += 1
                
                # 打印训练进度
                if episode_count % 10 == 0:
                    avg_reward = np.mean(recent_rewards)
                    elapsed_time = time.time() - start_time
                    print(f"Episode: {episode_count:4d} | "
                          f"Reward: {episode_reward:7.2f} | "
                          f"Avg(10): {avg_reward:7.2f} | "
                          f"Steps: {total_steps:6d} | "
                          f"Time: {elapsed_time:.1f}s")
                
                # 检查是否解决环境
                if len(recent_rewards) >= 10 and np.mean(recent_rewards) >= Config.SOLVE_REWARD:
                    print("\n" + "=" * 60)
                    print(f"环境已解决! 平均奖励: {np.mean(recent_rewards):.2f}")
                    print("=" * 60)
                    break
                
                # 重置环境
                state, _ = env.reset()
                episode_reward = 0
                episode_length = 0
        
        # 检查是否已解决
        if len(recent_rewards) >= 10 and np.mean(recent_rewards) >= Config.SOLVE_REWARD:
            break
        
        # 获取最后一个状态的价值估计
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(agent.device)
            next_value = agent.critic(state_tensor).item()
        
        # 更新策略
        loss_info = agent.update(next_value)
        
        # 记录损失
        losses['policy_loss'].append(loss_info['policy_loss'])
        losses['value_loss'].append(loss_info['value_loss'])
        losses['entropy'].append(loss_info['entropy'])
        
        # 打印损失信息
        if len(losses['policy_loss']) % 5 == 0:
            print(f"  -> Policy Loss: {loss_info['policy_loss']:.4f} | "
                  f"Value Loss: {loss_info['value_loss']:.4f} | "
                  f"Entropy: {loss_info['entropy']:.4f}")
    
    # ========================================
    # 训练结束
    # ========================================
    total_time = time.time() - start_time
    env.close()
    
    print("\n" + "=" * 60)
    print("训练完成!")
    print("=" * 60)
    print(f"总训练时间: {total_time:.2f} 秒")
    print(f"总回合数: {episode_count}")
    print(f"总步数: {total_steps}")
    
    # 计算最后 10 个回合的平均奖励
    if len(episode_rewards) >= 10:
        final_avg_reward = np.mean(episode_rewards[-10:])
        print(f"最后 10 回合平均奖励: {final_avg_reward:.2f}")
    else:
        final_avg_reward = np.mean(episode_rewards) if episode_rewards else 0
        print(f"平均奖励: {final_avg_reward:.2f}")
    
    # ========================================
    # 绘制训练曲线
    # ========================================
    plot_training_results(episode_rewards, losses)
    
    # 保存模型
    agent.save("ppo_lunarlander.pth")
    print("\n模型已保存至: ppo_lunarlander.pth")
    
    return episode_rewards, losses, final_avg_reward


def plot_training_results(episode_rewards, losses):
    """
    绘制训练结果曲线
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. 回合奖励曲线
    ax1 = axes[0, 0]
    ax1.plot(episode_rewards, alpha=0.6, label='Episode Reward')
    
    # 计算移动平均
    if len(episode_rewards) >= 10:
        moving_avg = np.convolve(episode_rewards, np.ones(10)/10, mode='valid')
        ax1.plot(range(9, len(episode_rewards)), moving_avg, 
                color='red', linewidth=2, label='Moving Avg (10)')
    
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward')
    ax1.set_title('Episode Rewards')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. 策略损失曲线
    ax2 = axes[0, 1]
    ax2.plot(losses['policy_loss'], color='blue', alpha=0.7)
    ax2.set_xlabel('Update Step')
    ax2.set_ylabel('Loss')
    ax2.set_title('Policy Loss')
    ax2.grid(True, alpha=0.3)
    
    # 3. 价值损失曲线
    ax3 = axes[1, 0]
    ax3.plot(losses['value_loss'], color='green', alpha=0.7)
    ax3.set_xlabel('Update Step')
    ax3.set_ylabel('Loss')
    ax3.set_title('Value Loss')
    ax3.grid(True, alpha=0.3)
    
    # 4. 熵曲线
    ax4 = axes[1, 1]
    ax4.plot(losses['entropy'], color='orange', alpha=0.7)
    ax4.set_xlabel('Update Step')
    ax4.set_ylabel('Entropy')
    ax4.set_title('Policy Entropy')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_results.png', dpi=150, bbox_inches='tight')
    print("\n训练曲线已保存至: training_results.png")
    
    plt.show()


def evaluate(model_path="ppo_lunarlander.pth", num_episodes=10):
    """
    评估训练好的模型
    """
    print("\n" + "=" * 60)
    print("模型评估")
    print("=" * 60)
    
    # 创建环境 (渲染模式)
    env = gym.make(Config.ENV_NAME)
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    # 加载模型
    agent = PPO(state_dim, action_dim, Config)
    agent.load(model_path)
    
    rewards = []
    
    for ep in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            # 选择动作 (使用贪婪策略)
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(agent.device)
                probs = agent.actor.get_action_probs(state_tensor)
                action = torch.argmax(probs, dim=-1).item()
            
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward
        
        rewards.append(episode_reward)
        print(f"Episode {ep + 1}: Reward = {episode_reward:.2f}")
    
    env.close()
    
    print("\n" + "-" * 60)
    print(f"平均奖励: {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")
    print(f"最大奖励: {np.max(rewards):.2f}")
    print(f"最小奖励: {np.min(rewards):.2f}")
    
    return rewards


# ============================================================================
# 主程序入口
# ============================================================================
if __name__ == "__main__":
    # 设置随机种子 (确保可复现)
    np.random.seed(42)
    torch.manual_seed(42)
    
    # 训练模型
    episode_rewards, losses, final_reward = train()
    
    # 生成执行报告
    print("\n" + "=" * 60)
    print("执行报告")
    print("=" * 60)
    print(f"""
PPO 算法执行报告
================

1. 环境信息
   - 环境名称: {Config.ENV_NAME}
   - 状态空间: 8 维连续
   - 动作空间: 4 个离散动作

2. 网络结构
   - 隐藏层数: {Config.NUM_HIDDEN_LAYERS}
   - 隐藏单元: {Config.HIDDEN_DIM}
   - 激活函数: Tanh

3. 训练参数
   - 学习率: {Config.LEARNING_RATE}
   - 折扣因子 (γ): {Config.GAMMA}
   - GAE Lambda: {Config.GAE_LAMBDA}
   - 裁剪参数 (ε): {Config.CLIP_EPSILON}
   - 批大小: {Config.BATCH_SIZE}
   - 更新轮数: {Config.N_EPOCHS}

4. 训练结果
   - 总回合数: {len(episode_rewards)}
   - 最后 10 回合平均奖励: {final_reward:.2f}
   - 最高回合奖励: {max(episode_rewards):.2f}

5. 文件输出
   - 模型文件: ppo_lunarlander.pth
   - 训练曲线: training_results.png
""")
    print("=" * 60)
