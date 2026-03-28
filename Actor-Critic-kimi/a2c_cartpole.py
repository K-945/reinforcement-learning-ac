"""
Advantage Actor-Critic (A2C) 算法实现
环境: CartPole-v1 (Gymnasium)
框架: PyTorch

A2C 核心思想:
- Actor: 学习策略 π(a|s), 输出动作概率分布
- Critic: 学习价值函数 V(s), 评估状态价值
- 优势函数: A(s,a) = Q(s,a) - V(s) ≈ r + γV(s') - V(s)
- Actor 使用策略梯度上升, 权重为优势函数
- Critic 使用 TD 误差最小化
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import gymnasium as gym
from collections import deque
import time


# 设置随机种子
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)


class ActorCriticNetwork(nn.Module):
    """
    共享参数的 Actor-Critic 网络
    共享底层特征提取, 分别输出策略和价值
    """
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super(ActorCriticNetwork, self).__init__()
        # 共享的特征提取层
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        # Actor 头: 输出动作概率
        self.actor_head = nn.Linear(hidden_dim, action_dim)
        # Critic 头: 输出状态价值
        self.critic_head = nn.Linear(hidden_dim, 1)
        
    def forward(self, state):
        features = self.shared(state)
        logits = self.actor_head(features)
        value = self.critic_head(features)
        return logits, value
    
    def get_action_and_value(self, state, action=None):
        """
        获取动作、对数概率、熵和价值
        用于训练和采样
        """
        logits, value = self.forward(state)
        probs = torch.softmax(logits, dim=-1)
        dist = Categorical(probs)
        
        if action is None:
            action = dist.sample()
        
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        
        return action, log_prob, entropy, value.squeeze(-1)


class A2CAgent:
    """
    A2C 智能体实现
    使用 n-step TD 或回合更新
    """
    def __init__(self, state_dim, action_dim, lr=3e-3, gamma=0.99, 
                 hidden_dim=128, entropy_coef=0.01, value_coef=0.5):
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        
        # 创建网络
        self.network = ActorCriticNetwork(state_dim, action_dim, hidden_dim)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)
        
        # 存储回合数据
        self.reset_buffers()
        
    def reset_buffers(self):
        """重置经验缓存"""
        self.states = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.log_probs = []
        self.values = []
        
    def choose_action(self, state, deterministic=False):
        """选择动作"""
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            logits, value = self.network(state_tensor)
            probs = torch.softmax(logits, dim=-1)
            
            if deterministic:
                action = torch.argmax(probs, dim=-1).item()
            else:
                dist = Categorical(probs)
                action = dist.sample().item()
            
            return action, value.item()
    
    def store_transition(self, state, action, reward, done, log_prob=None, value=None):
        """存储转移"""
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.dones.append(done)
        if log_prob is not None:
            self.log_probs.append(log_prob)
        if value is not None:
            self.values.append(value)
    
    def compute_returns_and_advantages(self, next_value=0):
        """
        计算回报和优势函数
        使用 GAE (Generalized Advantage Estimation) 或简单 TD
        """
        returns = []
        advantages = []
        
        # 从后向前计算
        R = next_value
        for r, done in zip(reversed(self.rewards), reversed(self.dones)):
            R = r + self.gamma * R * (1 - done)
            returns.insert(0, R)
        
        returns = torch.FloatTensor(returns)
        values = torch.FloatTensor(self.values) if self.values else returns
        
        # 计算优势: A = R - V(s)
        advantages = returns - values
        
        return returns, advantages
    
    def update(self, next_state=None):
        """
        更新网络参数
        """
        if len(self.states) == 0:
            return 0, 0
        
        # 获取下一状态价值 (用于计算最后一个状态的回报)
        next_value = 0
        if next_state is not None:
            with torch.no_grad():
                _, value = self.network(torch.FloatTensor(next_state).unsqueeze(0))
                next_value = value.item()
        
        # 计算回报和优势
        returns, advantages = self.compute_returns_and_advantages(next_value)
        
        # 转换为张量
        states = torch.FloatTensor(np.array(self.states))
        actions = torch.LongTensor(self.actions)
        
        # 前向传播获取新的 log_prob 和价值
        _, log_probs, entropy, values = self.network.get_action_and_value(states, actions)
        
        # 计算损失
        # Actor 损失: -log_prob * advantage
        actor_loss = -(log_probs * advantages.detach()).mean()
        
        # Critic 损失: MSE(returns, values)
        critic_loss = nn.MSELoss()(values, returns)
        
        # 熵奖励: 鼓励探索
        entropy_loss = -entropy.mean()
        
        # 总损失
        total_loss = actor_loss + self.value_coef * critic_loss + self.entropy_coef * entropy_loss
        
        # 反向传播
        self.optimizer.zero_grad()
        total_loss.backward()
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
        self.optimizer.step()
        
        # 清空缓存
        self.reset_buffers()
        
        return actor_loss.item(), critic_loss.item()


def train_a2c(env_name='CartPole-v1', max_episodes=1000, max_steps=500,
              print_interval=50, target_reward=475):
    """
    训练 A2C 智能体
    """
    # 创建环境
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    print(f"环境: {env_name}")
    print(f"状态维度: {state_dim}, 动作维度: {action_dim}")
    print("=" * 60)
    
    # 创建智能体
    agent = A2CAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        lr=3e-3,
        gamma=0.99,
        hidden_dim=128,
        entropy_coef=0.01,
        value_coef=0.5
    )
    
    # 记录
    episode_rewards = []
    recent_rewards = deque(maxlen=100)
    
    start_time = time.time()
    
    for episode in range(1, max_episodes + 1):
        state, _ = env.reset(seed=SEED + episode)
        episode_reward = 0
        
        for step in range(max_steps):
            # 选择动作
            action, value = agent.choose_action(state)
            
            # 执行动作
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # 存储转移
            agent.store_transition(state, action, reward, float(done), value=value)
            
            episode_reward += reward
            state = next_state
            
            if done:
                break
        
        # 回合结束时更新
        agent.update(next_state if not done else None)
        
        episode_rewards.append(episode_reward)
        recent_rewards.append(episode_reward)
        
        # 打印进度
        if episode % print_interval == 0:
            avg_reward = np.mean(list(recent_rewards))
            elapsed = time.time() - start_time
            print(f"Episode {episode:4d} | Avg Reward (last 100): {avg_reward:7.2f} | "
                  f"Time: {elapsed:6.1f}s")
            
            # 检查是否达到目标
            if avg_reward >= target_reward and episode >= 100:
                print(f"\n目标达成! 平均奖励 {avg_reward:.2f} >= {target_reward}")
                break
    
    total_time = time.time() - start_time
    print("=" * 60)
    print(f"训练完成! 总回合数: {len(episode_rewards)}, 总时间: {total_time:.1f}s")
    
    env.close()
    return agent, episode_rewards, total_time


def evaluate_agent(agent, env_name='CartPole-v1', n_episodes=5):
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
            action, _ = agent.choose_action(state, deterministic=True)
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
    """主函数"""
    ENV_NAME = 'CartPole-v1'
    MAX_EPISODES = 1000
    TARGET_REWARD = 475
    
    print("\n" + "=" * 60)
    print("Advantage Actor-Critic (A2C) 算法训练")
    print("=" * 60)
    print(f"环境: {ENV_NAME}")
    print(f"最大回合数: {MAX_EPISODES}")
    print(f"目标奖励: {TARGET_REWARD}")
    print(f"设备: CPU")
    print("=" * 60 + "\n")
    
    # 训练
    agent, train_rewards, train_time = train_a2c(
        env_name=ENV_NAME,
        max_episodes=MAX_EPISODES,
        target_reward=TARGET_REWARD
    )
    
    # 评估
    eval_rewards, avg_reward, std_reward = evaluate_agent(agent, ENV_NAME, n_episodes=5)
    
    # 执行报告
    print("\n" + "=" * 60)
    print("执行报告")
    print("=" * 60)
    print(f"算法: Advantage Actor-Critic (A2C)")
    print(f"环境: {ENV_NAME}")
    print(f"训练回合数: {len(train_rewards)}")
    print(f"训练时间: {train_time:.1f} 秒 ({train_time/60:.1f} 分钟)")
    print(f"最终评估奖励: {avg_reward:.2f} ± {std_reward:.2f}")
    
    # 计算最高平均奖励
    max_avg = max([np.mean(train_rewards[max(0,i-99):i+1]) for i in range(len(train_rewards))])
    print(f"训练期间最高平均奖励(最近100回合): {max_avg:.2f}")
    
    if avg_reward >= TARGET_REWARD:
        print(f"状态: 成功! 智能体已达到解决标准 ({TARGET_REWARD})")
    else:
        print(f"状态: 部分收敛。评估奖励 {avg_reward:.2f} 未达到目标 {TARGET_REWARD}")
    
    print("=" * 60)
    
    return agent, train_rewards, eval_rewards


if __name__ == "__main__":
    agent, train_rewards, eval_rewards = main()
