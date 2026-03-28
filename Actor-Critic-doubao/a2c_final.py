"""
Advantage Actor-Critic (A2C) Algorithm Implementation
Environment: CartPole-v1 / LunarLander-v3
Framework: PyTorch
Final Stable Version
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

# Actor-Critic 网络
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_size=64):
        super(ActorCritic, self).__init__()
        
        # Actor网络
        self.actor_fc1 = nn.Linear(state_dim, hidden_size)
        self.actor_fc2 = nn.Linear(hidden_size, hidden_size)
        self.actor_fc3 = nn.Linear(hidden_size, action_dim)
        
        # Critic网络
        self.critic_fc1 = nn.Linear(state_dim, hidden_size)
        self.critic_fc2 = nn.Linear(hidden_size, hidden_size)
        self.critic_fc3 = nn.Linear(hidden_size, 1)
        
        # 权重初始化
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x):
        # Actor前向传播
        a = F.relu(self.actor_fc1(x))
        a = F.relu(self.actor_fc2(a))
        action_logits = self.actor_fc3(a)
        
        # Critic前向传播
        c = F.relu(self.critic_fc1(x))
        c = F.relu(self.critic_fc2(c))
        state_value = self.critic_fc3(c)
        
        return action_logits, state_value

# A2C智能体
class A2CAgent:
    def __init__(self, state_dim, action_dim, lr=0.0003, gamma=0.99, hidden_size=64):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        
        # 初始化网络
        self.model = ActorCritic(state_dim, action_dim, hidden_size)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        
    def get_value(self, state):
        """获取状态价值"""
        state = torch.FloatTensor(state).unsqueeze(0)
        _, value = self.model(state)
        return value.item()
    
    def choose_action(self, state):
        """根据当前状态选择动作"""
        state = torch.FloatTensor(state).unsqueeze(0)
        action_logits, _ = self.model(state)
        
        # 使用logits创建分布
        dist = torch.distributions.Categorical(logits=action_logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        
        return action.item(), log_prob
    
    def update(self, states, actions, rewards, next_states, dones, log_probs):
        """更新网络参数"""
        # 转换为张量
        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(np.array(actions))
        rewards = torch.FloatTensor(np.array(rewards))
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(np.array(dones))
        log_probs = torch.stack(log_probs)
        
        # 获取当前状态和下一状态的价值
        _, current_values = self.model(states)
        _, next_values = self.model(next_states)
        
        current_values = current_values.squeeze(-1)
        next_values = next_values.squeeze(-1)
        
        # 计算TD目标和优势函数
        td_targets = rewards + self.gamma * next_values * (1 - dones)
        advantages = td_targets - current_values
        
        # 获取新的动作概率
        action_logits, _ = self.model(states)
        dist = torch.distributions.Categorical(logits=action_logits)
        new_log_probs = dist.log_prob(actions)
        
        # 计算Actor损失（策略梯度）
        actor_loss = -(new_log_probs * advantages.detach()).mean()
        
        # 计算Critic损失（均方误差）
        critic_loss = F.mse_loss(current_values, td_targets.detach())
        
        # 熵正则化
        entropy = dist.entropy().mean()
        
        # 总损失
        total_loss = actor_loss + 0.5 * critic_loss - 0.001 * entropy
        
        # 反向传播和优化
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
        self.optimizer.step()
        
        return actor_loss.item(), critic_loss.item(), entropy.item()

# 训练函数
def train(env_name='CartPole-v1', max_episodes=1000, max_steps=500, 
          lr=0.0003, gamma=0.99, hidden_size=64, 
          update_freq=5, target_reward=475, print_interval=10):
    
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
    
    # 经验存储
    states_buffer = []
    actions_buffer = []
    rewards_buffer = []
    next_states_buffer = []
    dones_buffer = []
    log_probs_buffer = []
    
    for episode in range(max_episodes):
        state, _ = env.reset()
        episode_reward = 0
        episode_steps = 0
        
        for step in range(max_steps):
            # 选择动作
            action, log_prob = agent.choose_action(state)
            
            # 执行动作
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # CartPole特殊奖励调整：保持步数奖励（每步+1），提前终止不额外惩罚
            # 让智能体自然学习最大化存活步数
            
            # 存储经验
            states_buffer.append(state)
            actions_buffer.append(action)
            rewards_buffer.append(reward)
            next_states_buffer.append(next_state)
            dones_buffer.append(done)
            log_probs_buffer.append(log_prob)
            
            # 更新状态
            state = next_state
            episode_reward += reward
            episode_steps += 1
            total_steps += 1
            
            # 定期更新
            if len(states_buffer) >= update_freq or done:
                agent.update(
                    states_buffer, actions_buffer, rewards_buffer,
                    next_states_buffer, dones_buffer, log_probs_buffer
                )
                
                # 清空缓冲区
                states_buffer = []
                actions_buffer = []
                rewards_buffer = []
                next_states_buffer = []
                dones_buffer = []
                log_probs_buffer = []
            
            if done:
                break
        
        # 记录回合奖励
        episode_rewards.append(episode_reward)
        avg_reward = np.mean(episode_rewards)
        
        # 打印训练信息
        if (episode + 1) % print_interval == 0:
            elapsed_time = time.time() - start_time
            print(f"Episode: {episode + 1:4d} | "
                  f"Steps: {episode_steps:3d} | "
                  f"Reward: {episode_reward:6.1f} | "
                  f"Avg Reward (last 100): {avg_reward:6.1f} | "
                  f"Time: {elapsed_time:.1f}s")
        
        # 提前停止条件
        if avg_reward >= target_reward and len(episode_rewards) >= 100:
            elapsed_time = time.time() - start_time
            print("\n" + "=" * 60)
            print(f"Environment Solved!")
            print(f"Average Reward: {avg_reward:.1f} (Target: {target_reward})")
            print(f"Episodes: {episode + 1} | Total Steps: {total_steps} | Time: {elapsed_time:.1f}s")
            print("=" * 60)
            break
    
    total_time = time.time() - start_time
    print(f"\nTotal Training Time: {total_time:.1f}s")
    
    # 保存模型
    torch.save(agent.model.state_dict(), f'a2c_{env_name}_model.pth')
    print(f"Model saved to a2c_{env_name}_model.pth")
    
    return agent, episode_rewards, total_time

# 评估函数
def evaluate(agent, env_name='CartPole-v1', num_episodes=5, max_steps=500):
    env = gym.make(env_name)
    agent.model.eval()
    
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
                action_logits, _ = agent.model(torch.FloatTensor(state).unsqueeze(0))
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
    
    agent.model.train()
    env.close()
    
    return avg_eval_reward

# 主程序
def main():
    set_seed(42)
    
    # 选择环境: 'CartPole-v1' (快速收敛) 或 'LunarLander-v3' (中等难度)
    use_cartpole = True  # 设置为False使用LunarLander-v3
    
    if use_cartpole:
        # CartPole-v1配置（快速收敛）
        env_name = 'CartPole-v1'
        max_episodes = 1500  # 增加训练回合
        max_steps = 500
        lr = 0.001  # 提高学习率加速学习
        gamma = 0.99
        hidden_size = 128  # 增加网络容量
        update_freq = 10   # 增加批处理大小
        target_reward = 475
        print_interval = 20
    else:
        # LunarLander-v3配置（需要更多训练时间）
        env_name = 'LunarLander-v3'
        max_episodes = 3000
        max_steps = 1000
        lr = 0.0003
        gamma = 0.99
        hidden_size = 128
        update_freq = 8
        target_reward = 200
        print_interval = 50
    
    # 训练
    agent, rewards, train_time = train(
        env_name=env_name,
        max_episodes=max_episodes,
        max_steps=max_steps,
        lr=lr,
        gamma=gamma,
        hidden_size=hidden_size,
        update_freq=update_freq,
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
