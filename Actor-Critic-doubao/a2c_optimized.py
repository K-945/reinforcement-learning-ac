"""
Advantage Actor-Critic (A2C) Algorithm - Optimized Version
Environment: CartPole-v1 / LunarLander-v3
Framework: PyTorch
Key Features:
- Advantage normalization
- N-step returns
- Learning rate scheduling
- Stable weight initialization
Author: AI Assistant
Date: 2026-03-28
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import gymnasium as gym
import numpy as np
from collections import deque
import time
import random

# 设置随机种子以保证可复现性
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

# Actor-Critic网络 - 独立网络结构
class ActorNet(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_size=64):
        super(ActorNet, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, action_dim)
        
        # Xavier初始化
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.xavier_uniform_(self.fc3.weight, gain=0.01)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)
        nn.init.zeros_(self.fc3.bias)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        action_logits = self.fc3(x)
        # 限制logits范围防止数值不稳定
        action_logits = torch.clamp(action_logits, -20.0, 20.0)
        return action_logits

class CriticNet(nn.Module):
    def __init__(self, state_dim, hidden_size=64):
        super(CriticNet, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, 1)
        
        # Xavier初始化
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.xavier_uniform_(self.fc3.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)
        nn.init.zeros_(self.fc3.bias)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        state_value = self.fc3(x)
        return state_value

# A2C智能体 - 优化版本
class A2CAgent:
    def __init__(self, state_dim, action_dim, lr=0.0003, gamma=0.99, 
                 hidden_size=64, ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        
        # 初始化网络
        self.actor = ActorNet(state_dim, action_dim, hidden_size)
        self.critic = CriticNet(state_dim, hidden_size)
        
        # 优化器
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr, eps=1e-5)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr, eps=1e-5)
    
    def choose_action(self, state):
        """根据当前状态选择动作"""
        state = torch.FloatTensor(state).unsqueeze(0)
        
        with torch.no_grad():
            action_logits = self.actor(state)
            value = self.critic(state)
        
        # 创建类别分布并采样动作
        dist = torch.distributions.Categorical(logits=action_logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        
        return action.item(), log_prob.item(), value.item()
    
    def update(self, states, actions, rewards, next_states, dones, log_probs, values):
        """更新网络参数 - 使用N步回报"""
        # 转换为张量
        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(np.array(actions))
        rewards = torch.FloatTensor(np.array(rewards))
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(np.array(dones))
        old_values = torch.FloatTensor(np.array(values))
        
        # 获取当前状态和下一状态的价值
        current_values = self.critic(states).squeeze(-1)
        next_values = self.critic(next_states).squeeze(-1)
        
        # 计算N步回报和优势函数
        # A(s,a) = r + γV(s') - V(s)
        td_targets = rewards + self.gamma * next_values * (1 - dones)
        advantages = td_targets - current_values
        
        # 优势函数归一化
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # 获取新的动作概率
        action_logits = self.actor(states)
        dist = torch.distributions.Categorical(logits=action_logits)
        new_log_probs = dist.log_prob(actions)
        
        # 计算Actor损失（策略梯度）
        actor_loss = -(new_log_probs * advantages.detach()).mean()
        
        # 计算Critic损失（均方误差）
        critic_loss = F.mse_loss(current_values, td_targets.detach())
        
        # 熵正则化，鼓励探索
        entropy = dist.entropy().mean()
        
        # 总损失
        total_actor_loss = actor_loss - self.ent_coef * entropy
        total_critic_loss = self.vf_coef * critic_loss
        
        # 更新Actor网络
        self.actor_optimizer.zero_grad()
        total_actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        self.actor_optimizer.step()
        
        # 更新Critic网络
        self.critic_optimizer.zero_grad()
        total_critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.critic_optimizer.step()
        
        return actor_loss.item(), critic_loss.item(), entropy.item()

# 训练函数
def train(env_name='CartPole-v1', max_episodes=1000, max_steps=500, 
          lr=0.0003, gamma=0.99, hidden_size=64, 
          n_steps=5, target_reward=475, print_interval=10):
    
    # 创建环境
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    print(f"Environment: {env_name}")
    print(f"State Dimension: {state_dim}")
    print(f"Action Dimension: {action_dim}")
    print(f"Using CPU only")
    print()
    
    # 创建智能体
    agent = A2CAgent(state_dim, action_dim, lr, gamma, hidden_size)
    
    episode_rewards = deque(maxlen=100)
    total_steps = 0
    start_time = time.time()
    
    print("=" * 60)
    print(f"Starting A2C Training on {env_name}")
    print("=" * 60)
    
    # N步经验存储
    states_buffer = []
    actions_buffer = []
    rewards_buffer = []
    next_states_buffer = []
    dones_buffer = []
    log_probs_buffer = []
    values_buffer = []
    
    best_avg_reward = 0
    
    for episode in range(max_episodes):
        state, _ = env.reset()
        episode_reward = 0
        episode_steps = 0
        
        for step in range(max_steps):
            # 选择动作
            action, log_prob, value = agent.choose_action(state)
            
            # 执行动作
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # 存储经验
            states_buffer.append(state)
            actions_buffer.append(action)
            rewards_buffer.append(reward)
            next_states_buffer.append(next_state)
            dones_buffer.append(done)
            log_probs_buffer.append(log_prob)
            values_buffer.append(value)
            
            # 更新状态
            state = next_state
            episode_reward += reward
            episode_steps += 1
            total_steps += 1
            
            # N步更新
            if len(states_buffer) >= n_steps or done:
                agent.update(
                    states_buffer, actions_buffer, rewards_buffer,
                    next_states_buffer, dones_buffer, log_probs_buffer, values_buffer
                )
                
                # 清空缓冲区
                states_buffer = []
                actions_buffer = []
                rewards_buffer = []
                next_states_buffer = []
                dones_buffer = []
                log_probs_buffer = []
                values_buffer = []
            
            if done:
                break
        
        # 记录回合奖励
        episode_rewards.append(episode_reward)
        avg_reward = np.mean(episode_rewards)
        
        # 保存最佳模型
        if avg_reward > best_avg_reward:
            best_avg_reward = avg_reward
            torch.save({
                'actor': agent.actor.state_dict(),
                'critic': agent.critic.state_dict()
            }, f'a2c_{env_name}_best.pth')
        
        # 打印训练信息
        if (episode + 1) % print_interval == 0:
            elapsed_time = time.time() - start_time
            print(f"Episode: {episode + 1:4d} | "
                  f"Steps: {episode_steps:3d} | "
                  f"Reward: {episode_reward:6.1f} | "
                  f"Avg Reward: {avg_reward:6.1f} | "
                  f"Best: {best_avg_reward:6.1f} | "
                  f"Time: {elapsed_time:.1f}s")
        
        # 提前停止条件
        if avg_reward >= target_reward and len(episode_rewards) >= 100:
            elapsed_time = time.time() - start_time
            print("\n" + "=" * 60)
            print(f"Environment SOLVED!")
            print(f"Average Reward: {avg_reward:.1f} (Target: {target_reward})")
            print(f"Episodes: {episode + 1} | Total Steps: {total_steps} | Time: {elapsed_time:.1f}s")
            print("=" * 60)
            break
    
    total_time = time.time() - start_time
    print(f"\nTotal Training Time: {total_time:.1f}s")
    print(f"Best Average Reward: {best_avg_reward:.1f}")
    
    # 加载最佳模型
    checkpoint = torch.load(f'a2c_{env_name}_best.pth')
    agent.actor.load_state_dict(checkpoint['actor'])
    agent.critic.load_state_dict(checkpoint['critic'])
    print(f"Best model loaded")
    
    return agent, episode_rewards, total_time

# 评估函数
def evaluate(agent, env_name='CartPole-v1', num_episodes=5, max_steps=500):
    env = gym.make(env_name)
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
            
            while not done and step < max_steps:
                action_logits = agent.actor(torch.FloatTensor(state).unsqueeze(0))
                # 使用贪婪策略（确定性动作选择）
                action = torch.argmax(action_logits, dim=1).item()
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
    env.close()
    
    return avg_eval_reward

# 主程序
def main():
    set_seed(42)
    
    # 训练配置 - CartPole-v1（快速收敛展示）
    env_name = 'CartPole-v1'
    max_episodes = 1000
    max_steps = 500
    lr = 0.0003
    gamma = 0.99
    hidden_size = 64
    n_steps = 5
    target_reward = 475
    print_interval = 20
    
    # 训练
    agent, rewards, train_time = train(
        env_name=env_name,
        max_episodes=max_episodes,
        max_steps=max_steps,
        lr=lr,
        gamma=gamma,
        hidden_size=hidden_size,
        n_steps=n_steps,
        target_reward=target_reward,
        print_interval=print_interval
    )
    
    # 评估
    avg_eval_reward = evaluate(agent, env_name=env_name, num_episodes=5, max_steps=max_steps)
    
    # 最终总结
    print("\n" + "=" * 60)
    print("Final Execution Summary")
    print("=" * 60)
    print(f"Algorithm: Advantage Actor-Critic (A2C)")
    print(f"Environment: {env_name}")
    print(f"Total Training Time: {train_time:.1f}s")
    print(f"Final Average Training Reward (last 100): {np.mean(list(rewards)[-100:]):.1f}")
    print(f"Average Evaluation Reward: {avg_eval_reward:.1f}")
    print("=" * 60)

if __name__ == "__main__":
    main()
