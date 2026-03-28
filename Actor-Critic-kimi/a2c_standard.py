"""
Advantage Actor-Critic (A2C) 标准实现
环境: CartPole-v1
框架: PyTorch

标准 A2C 算法:
1. 收集 n 个 step 的经验 (states, actions, rewards, dones)
2. 计算 R = r + γV(s') 作为目标价值
3. 计算优势 A = R - V(s)
4. 更新 Critic: 最小化 (R - V(s))^2
5. 更新 Actor: 最大化 log π(a|s) * A
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import gymnasium as gym
from collections import deque
import time


SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)


class ActorCritic(nn.Module):
    """Actor-Critic 网络"""
    def __init__(self, state_dim, action_dim, hidden_dim=64):
        super(ActorCritic, self).__init__()
        
        # 共享层
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh()
        )
        
        # Actor 头
        self.actor = nn.Linear(hidden_dim, action_dim)
        
        # Critic 头
        self.critic = nn.Linear(hidden_dim, 1)
        
    def forward(self, x):
        features = self.shared(x)
        return self.actor(features), self.critic(features)
    
    def get_value(self, x):
        return self.critic(self.shared(x))
    
    def get_action_and_value(self, x, action=None):
        logits, value = self.forward(x)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), value.squeeze(-1)


def compute_returns(rewards, dones, values, next_value, gamma):
    """计算折扣回报"""
    returns = []
    R = next_value
    for step in reversed(range(len(rewards))):
        R = rewards[step] + gamma * R * (1 - dones[step])
        returns.insert(0, R)
    return torch.tensor(returns, dtype=torch.float32)


def train():
    # 超参数
    env_name = 'CartPole-v1'
    num_steps = 128  # 每次更新的步数
    num_envs = 1
    total_timesteps = 100000
    gamma = 0.99
    lr = 3e-3
    gae_lambda = 0.95
    value_coef = 0.5
    entropy_coef = 0.01
    max_grad_norm = 0.5
    
    # 创建环境
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    print(f"环境: {env_name}")
    print(f"状态维度: {state_dim}, 动作维度: {action_dim}")
    print(f"总训练步数: {total_timesteps}")
    print("=" * 60)
    
    # 创建网络和优化器
    agent = ActorCritic(state_dim, action_dim, hidden_dim=64)
    optimizer = optim.Adam(agent.parameters(), lr=lr, eps=1e-5)
    
    # 初始化存储
    obs = torch.zeros((num_steps, state_dim))
    actions = torch.zeros((num_steps,), dtype=torch.long)
    log_probs = torch.zeros((num_steps,))
    rewards = torch.zeros((num_steps,))
    dones = torch.zeros((num_steps,))
    values = torch.zeros((num_steps,))
    
    # 训练记录
    episode_rewards = []
    recent_rewards = deque(maxlen=100)
    current_episode_reward = 0
    
    # 重置环境
    next_obs, _ = env.reset(seed=SEED)
    next_obs = torch.FloatTensor(next_obs)
    next_done = torch.zeros(1)
    
    num_updates = total_timesteps // num_steps
    start_time = time.time()
    
    for update in range(1, num_updates + 1):
        # 收集经验
        for step in range(num_steps):
            obs[step] = next_obs
            dones[step] = next_done
            
            with torch.no_grad():
                action, log_prob, _, value = agent.get_action_and_value(next_obs.unsqueeze(0))
                values[step] = value
            
            actions[step] = action
            log_probs[step] = log_prob
            
            # 执行动作
            next_obs_np, reward, terminated, truncated, _ = env.step(action.item())
            done = np.logical_or(terminated, truncated)
            
            rewards[step] = torch.tensor(reward)
            next_obs = torch.FloatTensor(next_obs_np)
            next_done = torch.tensor(float(done))
            
            current_episode_reward += reward
            
            if done:
                episode_rewards.append(current_episode_reward)
                recent_rewards.append(current_episode_reward)
                current_episode_reward = 0
                next_obs, _ = env.reset()
                next_obs = torch.FloatTensor(next_obs)
        
        # 计算优势
        with torch.no_grad():
            next_value = agent.get_value(next_obs.unsqueeze(0)).squeeze()
            
            # GAE 计算
            advantages = torch.zeros_like(rewards)
            last_gae = 0
            for t in reversed(range(num_steps)):
                if t == num_steps - 1:
                    next_non_terminal = 1.0 - next_done
                    next_v = next_value
                else:
                    next_non_terminal = 1.0 - dones[t + 1]
                    next_v = values[t + 1]
                
                delta = rewards[t] + gamma * next_v * next_non_terminal - values[t]
                last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
                advantages[t] = last_gae
            
            returns = advantages + values
        
        # 计算损失并更新
        _, new_log_probs, entropy, new_values = agent.get_action_and_value(obs, actions)
        
        # Policy loss
        policy_loss = -(new_log_probs * advantages.detach()).mean()
        
        # Value loss
        value_loss = ((new_values - returns) ** 2).mean()
        
        # Entropy loss
        entropy_loss = -entropy.mean()
        
        # Total loss
        loss = policy_loss + value_coef * value_loss + entropy_coef * entropy_loss
        
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
        optimizer.step()
        
        # 打印进度
        if update % 10 == 0 and len(recent_rewards) > 0:
            elapsed = time.time() - start_time
            steps_done = update * num_steps
            avg_reward = np.mean(list(recent_rewards))
            print(f"Update {update:4d} | Steps: {steps_done:6d} | "
                  f"Avg Reward (100 ep): {avg_reward:7.2f} | Time: {elapsed:6.1f}s")
            
            # 检查是否解决
            if avg_reward >= 475 and len(recent_rewards) >= 100:
                print(f"\n环境已解决! 平均奖励: {avg_reward:.2f}")
                break
    
    total_time = time.time() - start_time
    print("=" * 60)
    print(f"训练完成! 总步数: {update * num_steps}, 总时间: {total_time:.1f}s")
    
    env.close()
    return agent, episode_rewards, total_time


def evaluate(agent, env_name='CartPole-v1', n_episodes=5):
    """评估智能体"""
    env = gym.make(env_name)
    eval_rewards = []
    
    print("\n" + "=" * 60)
    print("开始评估...")
    print("=" * 60)
    
    for episode in range(1, n_episodes + 1):
        state, _ = env.reset(seed=SEED + 1000 + episode)
        episode_reward = 0
        done = False
        steps = 0
        
        while not done and steps < 500:
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                logits, _ = agent.forward(state_tensor)
                action = torch.argmax(logits, dim=-1).item()
            
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward
            steps += 1
        
        eval_rewards.append(episode_reward)
        print(f"评估 Episode {episode}: 奖励 = {episode_reward:6.1f}, 步数 = {steps}")
    
    avg_reward = np.mean(eval_rewards)
    std_reward = np.std(eval_rewards)
    
    print("-" * 60)
    print(f"评估结果: 平均奖励 = {avg_reward:7.2f} ± {std_reward:6.2f}")
    print("=" * 60)
    
    env.close()
    return eval_rewards, avg_reward, std_reward


def main():
    print("\n" + "=" * 60)
    print("Advantage Actor-Critic (A2C) 标准实现")
    print("=" * 60)
    print("环境: CartPole-v1")
    print("设备: CPU")
    print("=" * 60 + "\n")
    
    # 训练
    agent, train_rewards, train_time = train()
    
    # 评估
    eval_rewards, avg_reward, std_reward = evaluate(agent, n_episodes=5)
    
    # 报告
    print("\n" + "=" * 60)
    print("执行报告")
    print("=" * 60)
    print(f"算法: Advantage Actor-Critic (A2C)")
    print(f"环境: CartPole-v1")
    print(f"训练时间: {train_time:.1f} 秒 ({train_time/60:.1f} 分钟)")
    print(f"最终评估奖励: {avg_reward:.2f} ± {std_reward:.2f}")
    
    if len(train_rewards) >= 100:
        max_avg = max([np.mean(train_rewards[max(0,i-99):i+1]) for i in range(len(train_rewards))])
        print(f"训练期间最高平均奖励(最近100回合): {max_avg:.2f}")
    
    if avg_reward >= 475:
        print(f"状态: 成功! 智能体已达到解决标准 (475)")
    elif avg_reward >= 400:
        print(f"状态: 良好收敛")
    else:
        print(f"状态: 部分收敛")
    
    print("=" * 60)
    
    return agent, train_rewards, eval_rewards


if __name__ == "__main__":
    agent, train_rewards, eval_rewards = main()
