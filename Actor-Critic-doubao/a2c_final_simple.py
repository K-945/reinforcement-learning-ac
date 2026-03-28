"""
Advantage Actor-Critic (A2C) Algorithm - Final Simple Version
Environment: CartPole-v1
Framework: PyTorch
Minimal stable implementation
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

# 设置随机种子
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

# 简单的Actor-Critic网络
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_size=128):
        super(ActorCritic, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc_actor = nn.Linear(hidden_size, action_dim)
        self.fc_critic = nn.Linear(hidden_size, 1)
        
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        action_logits = self.fc_actor(x)
        state_value = self.fc_critic(x)
        return action_logits, state_value

# A2C智能体
class A2CAgent:
    def __init__(self, state_dim, action_dim, lr=0.005, gamma=0.99):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        
        self.model = ActorCritic(state_dim, action_dim)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
    
    def choose_action(self, state):
        state = torch.FloatTensor(state).unsqueeze(0)
        action_logits, _ = self.model(state)
        probs = F.softmax(action_logits, dim=-1)
        action = torch.multinomial(probs, 1).item()
        return action, torch.log(probs[0, action])
    
    def update(self, states, actions, rewards, next_states, dones):
        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(np.array(actions))
        rewards = torch.FloatTensor(np.array(rewards))
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(np.array(dones))
        
        # 前向传播
        action_logits, current_values = self.model(states)
        _, next_values = self.model(next_states)
        
        current_values = current_values.squeeze(-1)
        next_values = next_values.squeeze(-1)
        
        # 计算目标和优势
        td_targets = rewards + self.gamma * next_values * (1 - dones)
        advantages = td_targets - current_values
        
        # 计算损失
        all_log_probs = F.log_softmax(action_logits, dim=-1)
        log_probs = all_log_probs[range(len(actions)), actions]
        
        actor_loss = -(log_probs * advantages.detach()).mean()
        critic_loss = F.mse_loss(current_values, td_targets.detach())
        entropy = -(F.softmax(action_logits, dim=-1) * all_log_probs).sum(dim=1).mean()
        
        total_loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy
        
        # 反向传播
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
        self.optimizer.step()
        
        return actor_loss.item(), critic_loss.item()

# 训练函数
def train():
    env_name = 'CartPole-v1'
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    print(f"Environment: {env_name}")
    print(f"State Dim: {state_dim}, Action Dim: {action_dim}")
    
    agent = A2CAgent(state_dim, action_dim, lr=0.005, gamma=0.99)
    
    episode_rewards = deque(maxlen=100)
    max_episodes = 1500
    max_steps = 500
    update_freq = 10
    
    print("\nStarting Training...")
    print("=" * 50)
    
    states_buf, actions_buf, rewards_buf, next_states_buf, dones_buf = [], [], [], [], []
    
    for episode in range(max_episodes):
        state, _ = env.reset()
        episode_reward = 0
        
        for step in range(max_steps):
            action, _ = agent.choose_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            states_buf.append(state)
            actions_buf.append(action)
            rewards_buf.append(reward)
            next_states_buf.append(next_state)
            dones_buf.append(done)
            
            state = next_state
            episode_reward += reward
            
            if len(states_buf) >= update_freq or done:
                agent.update(states_buf, actions_buf, rewards_buf, next_states_buf, dones_buf)
                states_buf, actions_buf, rewards_buf, next_states_buf, dones_buf = [], [], [], [], []
            
            if done:
                break
        
        episode_rewards.append(episode_reward)
        avg_reward = np.mean(episode_rewards)
        
        if (episode + 1) % 20 == 0:
            print(f"Episode: {episode + 1:4d} | Reward: {episode_reward:6.1f} | Avg: {avg_reward:6.1f}")
        
        if avg_reward >= 475 and len(episode_rewards) >= 100:
            print(f"\nSolved! Avg Reward: {avg_reward:.1f}")
            break
    
    # 评估
    print("\n" + "=" * 50)
    print("Evaluating...")
    agent.model.eval()
    eval_rewards = []
    
    with torch.no_grad():
        for i in range(5):
            state, _ = env.reset()
            total_reward = 0
            done = False
            while not done:
                action_logits, _ = agent.model(torch.FloatTensor(state).unsqueeze(0))
                action = torch.argmax(action_logits, dim=1).item()
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                state = next_state
                total_reward += reward
            eval_rewards.append(total_reward)
            print(f"Eval {i + 1}: {total_reward:.1f}")
    
    print(f"\nAverage Eval Reward: {np.mean(eval_rewards):.1f}")
    env.close()
    
    # 保存模型
    torch.save(agent.model.state_dict(), 'a2c_cartpole_final.pth')
    print("\nModel saved!")

if __name__ == "__main__":
    set_seed(42)
    train()
