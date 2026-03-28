"""
Advantage Actor-Critic (A2C) 算法实现
环境: LunarLander-v2 (Gymnasium)
框架: PyTorch
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import gymnasium as gym
from collections import deque
import time


# 设置随机种子以确保可复现性
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)


class ActorNetwork(nn.Module):
    """
    Actor 网络: 输出动作概率分布 (策略)
    """
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(ActorNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=-1)
        
    def forward(self, state):
        x = self.relu(self.fc1(state))
        x = self.relu(self.fc2(x))
        logits = self.fc3(x)
        probs = self.softmax(logits)
        return probs


class CriticNetwork(nn.Module):
    """
    Critic 网络: 输出状态价值函数 V(s)
    """
    def __init__(self, state_dim, hidden_dim=256):
        super(CriticNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)
        self.relu = nn.ReLU()
        
    def forward(self, state):
        x = self.relu(self.fc1(state))
        x = self.relu(self.fc2(x))
        value = self.fc3(x)
        return value


class A2CAgent:
    """
    A2C 智能体
    使用优势函数 A(s,a) = r + γV(s') - V(s) 进行策略更新
    """
    def __init__(self, state_dim, action_dim, lr_actor=3e-4, lr_critic=1e-3, 
                 gamma=0.99, hidden_dim=256):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        
        # 创建网络
        self.actor = ActorNetwork(state_dim, action_dim, hidden_dim)
        self.critic = CriticNetwork(state_dim, hidden_dim)
        
        # 优化器
        self.optimizer_actor = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.optimizer_critic = optim.Adam(self.critic.parameters(), lr=lr_critic)
        
        # 存储单步经验
        self.states = []
        self.actions = []
        self.rewards = []
        self.next_states = []
        self.dones = []
        
    def choose_action(self, state, deterministic=False):
        """
        根据当前策略选择动作
        deterministic: 如果为True, 选择概率最高的动作(用于评估)
        """
        state = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            probs = self.actor(state)
        
        if deterministic:
            action = torch.argmax(probs).item()
        else:
            dist = Categorical(probs)
            action = dist.sample().item()
        
        return action
    
    def store_transition(self, state, action, reward, next_state, done):
        """存储单步转移"""
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.next_states.append(next_state)
        self.dones.append(done)
    
    def update(self):
        """
        使用 A2C 算法更新网络
        计算优势函数: A(s,a) = r + γV(s') - V(s)
        """
        if len(self.states) == 0:
            return 0, 0
        
        # 转换为张量
        states = torch.FloatTensor(np.array(self.states))
        actions = torch.LongTensor(self.actions)
        rewards = torch.FloatTensor(self.rewards)
        next_states = torch.FloatTensor(np.array(self.next_states))
        dones = torch.FloatTensor(self.dones)
        
        # 计算当前状态价值 V(s)
        values = self.critic(states).squeeze()
        
        # 计算下一状态价值 V(s')
        with torch.no_grad():
            next_values = self.critic(next_states).squeeze()
        
        # 计算 TD 目标: r + γV(s') * (1 - done)
        td_targets = rewards + self.gamma * next_values * (1 - dones)
        
        # 计算优势函数: A(s,a) = TD_target - V(s)
        advantages = td_targets - values
        
        # Critic 损失: 均方误差
        critic_loss = nn.MSELoss()(values, td_targets.detach())
        
        # Actor 损失: 策略梯度乘以优势函数
        probs = self.actor(states)
        dist = Categorical(probs)
        log_probs = dist.log_prob(actions)
        actor_loss = -(log_probs * advantages.detach()).mean()
        
        # 添加熵正则化以鼓励探索
        entropy = dist.entropy().mean()
        actor_loss = actor_loss - 0.01 * entropy
        
        # 更新 Critic
        self.optimizer_critic.zero_grad()
        critic_loss.backward()
        self.optimizer_critic.step()
        
        # 更新 Actor
        self.optimizer_actor.zero_grad()
        actor_loss.backward()
        self.optimizer_actor.step()
        
        # 清空经验缓存
        self.states = []
        self.actions = []
        self.rewards = []
        self.next_states = []
        self.dones = []
        
        return actor_loss.item(), critic_loss.item()


def train_a2c(env_name='CartPole-v1', max_episodes=1000, max_steps=1000, 
              print_interval=50, target_reward=200):
    """
    训练 A2C 智能体
    
    参数:
        env_name: 环境名称
        max_episodes: 最大训练回合数
        max_steps: 每回合最大步数
        print_interval: 打印间隔
        target_reward: 目标平均奖励(达到后停止训练)
    """
    # 创建环境
    env = gym.make(env_name)
    
    # 获取环境维度
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    print(f"环境: {env_name}")
    print(f"状态维度: {state_dim}, 动作维度: {action_dim}")
    print("=" * 60)
    
    # 创建智能体 (CartPole 使用较小的网络)
    agent = A2CAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        lr_actor=1e-3,
        lr_critic=1e-3,
        gamma=0.99,
        hidden_dim=128
    )
    
    # 记录奖励
    episode_rewards = []
    recent_rewards = deque(maxlen=100)
    
    # 训练计时
    start_time = time.time()
    
    for episode in range(1, max_episodes + 1):
        state, _ = env.reset(seed=SEED + episode)
        episode_reward = 0
        
        for step in range(max_steps):
            # 选择动作
            action = agent.choose_action(state)
            
            # 执行动作
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # 存储转移
            agent.store_transition(state, action, reward, next_state, float(done))
            
            episode_reward += reward
            state = next_state
            
            # 每步更新 (在线学习)
            if len(agent.states) >= 5 or done:  # 小批量更新或回合结束
                agent.update()
            
            if done:
                break
        
        # 确保回合结束时更新
        agent.update()
        
        episode_rewards.append(episode_reward)
        recent_rewards.append(episode_reward)
        
        # 打印进度
        if episode % print_interval == 0:
            avg_reward = np.mean(list(recent_rewards))
            elapsed = time.time() - start_time
            print(f"Episode {episode:4d} | Avg Reward (last 100): {avg_reward:8.2f} | "
                  f"Time: {elapsed:6.1f}s")
            
            # 如果达到目标奖励, 提前停止
            if avg_reward >= target_reward and episode > 100:
                print(f"\n目标达成! 平均奖励 {avg_reward:.2f} >= {target_reward}")
                break
    
    total_time = time.time() - start_time
    print("=" * 60)
    print(f"训练完成! 总回合数: {len(episode_rewards)}, 总时间: {total_time:.1f}s")
    
    env.close()
    return agent, episode_rewards, total_time


def evaluate_agent(agent, env_name='CartPole-v1', n_episodes=5, render=False):
    """
    评估训练好的智能体
    
    参数:
        agent: 训练好的 A2C 智能体
        env_name: 环境名称
        n_episodes: 评估回合数
        render: 是否渲染(这里禁用, 因为是 CPU 环境)
    """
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
        
        while not done and steps < 1000:
            # 使用确定性策略
            action = agent.choose_action(state, deterministic=True)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward
            steps += 1
        
        eval_rewards.append(episode_reward)
        print(f"评估 Episode {episode}: 奖励 = {episode_reward:8.2f}, 步数 = {steps}")
    
    avg_reward = np.mean(eval_rewards)
    std_reward = np.std(eval_rewards)
    
    print("-" * 60)
    print(f"评估结果: 平均奖励 = {avg_reward:8.2f} ± {std_reward:6.2f}")
    print("=" * 60)
    
    env.close()
    return eval_rewards, avg_reward, std_reward


def main():
    """主函数: 训练并评估 A2C 智能体"""
    
    # 配置参数
    ENV_NAME = 'CartPole-v1'
    MAX_EPISODES = 500  # 限制回合数以控制训练时间
    TARGET_REWARD = 475  # CartPole-v1 的解决阈值 (连续100回合平均奖励>=475)
    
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
    
    # 输出执行报告
    print("\n" + "=" * 60)
    print("执行报告")
    print("=" * 60)
    print(f"算法: Advantage Actor-Critic (A2C)")
    print(f"环境: {ENV_NAME}")
    print(f"训练回合数: {len(train_rewards)}")
    print(f"训练时间: {train_time:.1f} 秒 ({train_time/60:.1f} 分钟)")
    print(f"最终评估奖励: {avg_reward:.2f} ± {std_reward:.2f}")
    print(f"训练期间最高平均奖励(最近100回合): {max([np.mean(train_rewards[max(0,i-99):i+1]) for i in range(len(train_rewards))]):.2f}")
    
    if avg_reward >= TARGET_REWARD:
        print(f"状态: 成功! 智能体已达到解决标准 ({TARGET_REWARD})")
    else:
        print(f"状态: 部分收敛。建议增加训练回合数或调整超参数。")
    
    print("=" * 60)
    
    return agent, train_rewards, eval_rewards


if __name__ == "__main__":
    agent, train_rewards, eval_rewards = main()
