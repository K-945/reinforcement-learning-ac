"""
Advantage Actor-Critic (A2C) Algorithm Implementation
Environment: LunarLander-v3
Framework: PyTorch
Author: AI Assistant
Date: 2026-03-28
优化版本：使用N步回报和更高效的训练策略
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import gymnasium as gym
import numpy as np
from collections import namedtuple, deque
import time
import random

# 定义超参数
HyperParams = namedtuple('HyperParams', [
    'lr_actor', 'lr_critic', 'gamma', 'gae_lambda',
    'hidden_size', 'max_episodes', 'max_steps',
    'n_steps', 'target_reward', 'print_interval'
])

# 设置超参数 - 优化版本（调整以提高性能）
hp = HyperParams(
    lr_actor=0.0003,        # 调整Actor学习率
    lr_critic=0.001,        # 调整Critic学习率
    gamma=0.99,             # 折扣因子
    gae_lambda=0.95,        # GAE参数
    hidden_size=128,        # 隐藏层大小
    max_episodes=3000,      # 增加训练回合数
    max_steps=1000,         # 每回合最大步数
    n_steps=8,              # 增加N步回报
    target_reward=200,      # 目标奖励（提前停止条件）
    print_interval=50       # 打印间隔
)

# 设置随机种子以保证可复现性
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

# Actor网络（策略）
class ActorNet(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_size):
        super(ActorNet, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, action_dim)
        
        # 权重初始化
        self._init_weights()
        
    def _init_weights(self):
        for layer in [self.fc1, self.fc2]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        # Actor输出层使用更小的初始权重
        nn.init.xavier_uniform_(self.fc3.weight, gain=0.01)
        nn.init.zeros_(self.fc3.bias)
        
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        action_logits = self.fc3(x)
        return action_logits

# Critic网络（价值）
class CriticNet(nn.Module):
    def __init__(self, state_dim, hidden_size):
        super(CriticNet, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, 1)
        
        # 权重初始化
        self._init_weights()
        
    def _init_weights(self):
        for layer in [self.fc1, self.fc2, self.fc3]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        state_value = self.fc3(x)
        return state_value

# A2C智能体 - 优化版本
class A2CAgent:
    def __init__(self, state_dim, action_dim, hyper_params):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hp = hyper_params
        
        # 使用独立网络提高稳定性
        self.actor = ActorNet(state_dim, action_dim, hyper_params.hidden_size)
        self.critic = CriticNet(state_dim, hyper_params.hidden_size)
        
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=hyper_params.lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=hyper_params.lr_critic)
        
        # 学习率调度器
        self.actor_scheduler = optim.lr_scheduler.StepLR(
            self.actor_optimizer, step_size=500, gamma=0.95)
        self.critic_scheduler = optim.lr_scheduler.StepLR(
            self.critic_optimizer, step_size=500, gamma=0.95)
        
        # 初始化N步经验存储
        self.reset_buffer()
        
    def reset_buffer(self):
        """重置经验缓冲区"""
        self.states = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.log_probs = []
        self.values = []
        
    def normalize_state(self, state):
        """状态归一化处理"""
        # LunarLander-v3状态范围
        # [x, y, vx, vy, theta, omega, left_leg, right_leg]
        # x: [-2.5, 2.5], y: [-2.5, 2.5]
        # vx: [-10, 10], vy: [-10, 10]
        # theta: [-pi, pi], omega: [-10, 10]
        # left_leg: [0, 1], right_leg: [0, 1]
        state = np.array(state, dtype=np.float32)
        
        # 归一化到 [-1, 1] 范围
        state[0] /= 2.5   # x
        state[1] /= 2.5   # y
        state[2] /= 10.0  # vx
        state[3] /= 10.0  # vy
        state[4] /= np.pi # theta
        state[5] /= 10.0  # omega
        
        return state
    
    def choose_action(self, state):
        """根据当前状态选择动作"""
        state = self.normalize_state(state)
        state = torch.FloatTensor(state).unsqueeze(0)
        
        # 添加数值稳定性检查
        if torch.isnan(state).any() or torch.isinf(state).any():
            state = torch.nan_to_num(state, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # 使用独立网络
        action_logits = self.actor(state)
        value = self.critic(state)
        
        # 检查logits是否有效
        if torch.isnan(action_logits).any() or torch.isinf(action_logits).any():
            action_logits = torch.nan_to_num(action_logits, nan=0.0, posinf=10.0, neginf=-10.0)
        
        # 限制logits范围
        action_logits = torch.clamp(action_logits, -20.0, 20.0)
        
        dist = torch.distributions.Categorical(logits=action_logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        
        return action.item(), log_prob, value.squeeze()
    
    def store_transition(self, state, action, reward, done, log_prob, value):
        """存储转换到N步缓冲区"""
        state = self.normalize_state(state)
        self.states.append(torch.FloatTensor(state))
        self.actions.append(torch.tensor(action))
        self.rewards.append(reward)
        self.dones.append(done)
        self.log_probs.append(log_prob)
        self.values.append(value)
    
    def compute_returns_and_advantages(self, next_value):
        """计算N步回报和优势函数（使用GAE）"""
        n = len(self.rewards)
        returns = np.zeros(n, dtype=np.float32)
        advantages = np.zeros(n, dtype=np.float32)
        
        # 从后往前计算
        gae = 0
        returns[-1] = self.rewards[-1] + self.hp.gamma * next_value * (1 - self.dones[-1])
        
        for t in reversed(range(n)):
            if t == n - 1:
                next_value_t = next_value
                next_non_terminal = 1.0 - self.dones[t]
            else:
                next_value_t = self.values[t + 1]
                next_non_terminal = 1.0 - self.dones[t]
            
            delta = self.rewards[t] + self.hp.gamma * next_value_t * next_non_terminal - self.values[t]
            gae = delta + self.hp.gamma * self.hp.gae_lambda * next_non_terminal * gae
            advantages[t] = gae
            returns[t] = advantages[t] + self.values[t]
        
        return torch.tensor(returns), torch.tensor(advantages)
    
    def update(self, next_state):
        """使用N步回报更新网络"""
        if len(self.states) == 0:
            return
        
        # 获取下一个状态的价值（归一化）
        next_state = self.normalize_state(next_state)
        next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0)
        next_value = self.critic(next_state_tensor)
        next_value = next_value.item()
        
        # 转换为张量
        states = torch.stack(self.states)
        actions = torch.stack(self.actions)
        
        # 计算回报和优势
        returns, advantages = self.compute_returns_and_advantages(next_value)
        
        # 标准化优势
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # 前向传播获取新的预测
        action_logits = self.actor(states)
        values = self.critic(states).squeeze(-1)
        
        # 添加数值稳定性检查
        if torch.isnan(action_logits).any() or torch.isinf(action_logits).any():
            action_logits = torch.nan_to_num(action_logits, nan=0.0, posinf=10.0, neginf=-10.0)
        
        # 限制logits范围防止极端值
        action_logits = torch.clamp(action_logits, -20.0, 20.0)
        
        dist = torch.distributions.Categorical(logits=action_logits)
        log_probs = dist.log_prob(actions)
        
        # 计算Actor损失（策略梯度）
        actor_loss = -(log_probs * advantages.detach()).mean()
        
        # 计算Critic损失（均方误差）
        critic_loss = F.mse_loss(values, returns)
        
        # 熵正则化（鼓励探索）
        entropy = dist.entropy().mean()
        actor_loss = actor_loss - 0.001 * entropy
        
        # 更新Actor网络
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=0.5)
        self.actor_optimizer.step()
        self.actor_scheduler.step()
        
        # 更新Critic网络
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=0.5)
        self.critic_optimizer.step()
        self.critic_scheduler.step()
        
        # 清空经验存储
        self.reset_buffer()
        
        return actor_loss.item(), critic_loss.item(), entropy.item()
    
    def save_model(self, path='a2c_model.pth'):
        """保存模型"""
        torch.save({
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic_optimizer_state_dict': self.critic_optimizer.state_dict(),
        }, path)
        print(f"Model saved to {path}")
    
    def load_model(self, path='a2c_model.pth'):
        """加载模型"""
        checkpoint = torch.load(path)
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])
        print(f"Model loaded from {path}")

# 训练函数
def train_agent(env, agent, hyper_params):
    episode_rewards = deque(maxlen=100)  # 存储最近100个回合的奖励
    total_steps = 0
    start_time = time.time()
    
    print("=" * 60)
    print("Starting A2C Training on LunarLander-v3 (Optimized)")
    print(f"Configuration: {hyper_params}")
    print("=" * 60)
    
    for episode in range(hyper_params.max_episodes):
        state, _ = env.reset()
        episode_reward = 0
        episode_steps = 0
        
        for step in range(hyper_params.max_steps):
            # 选择动作
            action, log_prob, value = agent.choose_action(state)
            
            # 执行动作
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # 存储经验
            agent.store_transition(state, action, reward, done, log_prob, value)
            
            # 更新状态和奖励
            state = next_state
            episode_reward += reward
            episode_steps += 1
            total_steps += 1
            
            # N步更新
            if len(agent.states) >= hyper_params.n_steps or done:
                agent.update(next_state)
            
            if done:
                break
        
        # 剩余经验更新
        if len(agent.states) > 0:
            agent.update(state)
        
        # 记录回合奖励
        episode_rewards.append(episode_reward)
        avg_reward = np.mean(episode_rewards)
        
        # 打印训练信息
        if (episode + 1) % hyper_params.print_interval == 0:
            elapsed_time = time.time() - start_time
            print(f"Episode: {episode + 1:4d} | "
                  f"Steps: {episode_steps:3d} | "
                  f"Reward: {episode_reward:6.1f} | "
                  f"Avg Reward (last 100): {avg_reward:6.1f} | "
                  f"Time: {elapsed_time:.1f}s | "
                  f"Actor LR: {agent.actor_optimizer.param_groups[0]['lr']:.6f}")
        
        # 提前停止条件
        if avg_reward >= hyper_params.target_reward and len(episode_rewards) >= 100:
            elapsed_time = time.time() - start_time
            print("\n" + "=" * 60)
            print(f"Environment Solved!")
            print(f"Average Reward: {avg_reward:.1f} (Target: {hyper_params.target_reward})")
            print(f"Episodes: {episode + 1} | Total Steps: {total_steps} | Time: {elapsed_time:.1f}s")
            print("=" * 60)
            break
    
    return episode_rewards

# 评估函数
def evaluate_agent(env, agent, num_episodes=5):
    agent.actor.eval()
    agent.critic.eval()
    
    eval_rewards = []
    print("\n" + "=" * 60)
    print(f"Evaluating Agent for {num_episodes} episodes...")
    print("=" * 60)
    
    with torch.no_grad():
        for episode in range(num_episodes):
            state, _ = env.reset()
            episode_reward = 0
            done = False
            step = 0
            
            while not done and step < 1000:
                state_norm = agent.normalize_state(state)
                action_logits = agent.actor(torch.FloatTensor(state_norm).unsqueeze(0))
                action = torch.argmax(action_logits, dim=1).item()  # 使用贪婪策略
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                
                state = next_state
                episode_reward += reward
                step += 1
            
            eval_rewards.append(episode_reward)
            print(f"Evaluation Episode {episode + 1}: Reward = {episode_reward:.1f}")
    
    avg_eval_reward = np.mean(eval_rewards)
    print("-" * 60)
    print(f"Average Evaluation Reward: {avg_eval_reward:.1f}")
    print("=" * 60)
    
    agent.actor.train()
    agent.critic.train()
    
    return avg_eval_reward

# 主程序
def main():
    # 设置随机种子
    set_seed(42)
    
    # 创建环境（禁用渲染以加快训练）
    env = gym.make('LunarLander-v3')
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    print(f"Environment: LunarLander-v3")
    print(f"State Dimension: {state_dim}")
    print(f"Action Dimension: {action_dim}")
    print(f"Using CPU only")
    print()
    
    # 创建智能体
    agent = A2CAgent(state_dim, action_dim, hp)
    
    # 训练智能体
    train_start = time.time()
    episode_rewards = train_agent(env, agent, hp)
    train_time = time.time() - train_start
    
    print(f"\nTotal Training Time: {train_time:.1f}s")
    
    # 保存模型
    agent.save_model()
    
    # 评估智能体
    evaluate_agent(env, agent, num_episodes=5)
    
    # 关闭环境
    env.close()
    
    print("\n" + "=" * 60)
    print("Execution Summary")
    print("=" * 60)
    print(f"Algorithm: Advantage Actor-Critic (A2C) - Optimized")
    print(f"Environment: LunarLander-v3")
    print(f"Total Training Time: {train_time:.1f}s")
    print(f"Final Average Reward (last 100 episodes): {np.mean(list(episode_rewards)[-100:]):.1f}")
    print(f"Model saved as: a2c_model.pth")
    print("=" * 60)

if __name__ == "__main__":
    main()
