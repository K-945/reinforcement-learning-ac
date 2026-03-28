"""
PPO (Proximal Policy Optimization) 算法实现
用于训练 LunarLander-v2 环境

作者: AI Assistant
日期: 2026-03-28
环境: ai_env (torch, gymnasium[box2d], numpy, matplotlib)
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt
from collections import deque
import time
import os


# ============================================
# 超参数配置
# ============================================
class Config:
    """PPO 训练超参数配置类"""
    # 环境参数
    ENV_NAME = 'LunarLander-v3'  # 环境名称
    STATE_DIM = 8                # 状态空间维度
    ACTION_DIM = 4               # 动作空间维度（离散动作）
    
    # 网络结构参数
    HIDDEN_DIM = 128             # 隐藏层维度
    
    # PPO 算法参数
    LR_ACTOR = 3e-4              # Actor 学习率
    LR_CRITIC = 1e-3             # Critic 学习率
    GAMMA = 0.99                 # 折扣因子
    LAMBDA = 0.95                # GAE 参数
    EPSILON = 0.2                # PPO 裁剪参数
    K_EPOCHS = 4                 # 每次更新迭代次数
    
    # 训练参数
    MAX_EPISODES = 800           # 最大训练回合数
    BATCH_SIZE = 64              # 批次大小
    BUFFER_SIZE = 2048           # 经验缓冲区大小
    
    # 其他参数
    SEED = 42                    # 随机种子
    DEVICE = 'cpu'               # 强制使用 CPU
    PRINT_INTERVAL = 10          # 打印间隔
    PLOT_INTERVAL = 50           # 绘图间隔
    SAVE_INTERVAL = 100          # 保存模型间隔


# ============================================
# Actor 网络定义
# ============================================
class Actor(nn.Module):
    """
    Actor 网络：策略网络，输出动作概率分布
    
    结构：输入层 -> 隐藏层1 -> 隐藏层2 -> 输出层（Softmax）
    输入：状态 (batch_size, state_dim)
    输出：动作概率分布 (batch_size, action_dim)
    """
    
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super(Actor, self).__init__()
        
        # 定义网络层
        self.fc1 = nn.Linear(state_dim, hidden_dim)   # 第一层全连接
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)  # 第二层全连接
        self.fc3 = nn.Linear(hidden_dim, action_dim)  # 输出层
        
        # 激活函数
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=-1)
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """使用 Xavier 初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, state):
        """
        前向传播
        
        Args:
            state: 状态张量，形状为 (batch_size, state_dim)
        
        Returns:
            action_probs: 动作概率分布，形状为 (batch_size, action_dim)
        """
        x = self.relu(self.fc1(state))   # 第一层: Linear + ReLU
        x = self.relu(self.fc2(x))       # 第二层: Linear + ReLU
        x = self.fc3(x)                  # 输出层: Linear
        action_probs = self.softmax(x)   # Softmax 归一化
        return action_probs
    
    def get_action(self, state):
        """
        根据状态采样动作
        
        Args:
            state: 状态张量
        
        Returns:
            action: 采样的动作索引
            log_prob: 动作的对数概率
        """
        action_probs = self.forward(state)
        dist = torch.distributions.Categorical(action_probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action.item(), log_prob
    
    def evaluate(self, state, action):
        """
        评估给定状态下动作的概率
        
        Args:
            state: 状态张量，形状为 (batch_size, state_dim)
            action: 动作张量，形状为 (batch_size,)
        
        Returns:
            log_probs: 动作的对数概率
            entropy: 策略的熵（用于探索）
        """
        action_probs = self.forward(state)
        dist = torch.distributions.Categorical(action_probs)
        log_probs = dist.log_prob(action)
        entropy = dist.entropy()
        return log_probs, entropy


# ============================================
# Critic 网络定义
# ============================================
class Critic(nn.Module):
    """
    Critic 网络：价值网络，输出状态价值估计
    
    结构：输入层 -> 隐藏层1 -> 隐藏层2 -> 输出层
    输入：状态 (batch_size, state_dim)
    输出：状态价值 (batch_size, 1)
    """
    
    def __init__(self, state_dim, hidden_dim=128):
        super(Critic, self).__init__()
        
        # 定义网络层
        self.fc1 = nn.Linear(state_dim, hidden_dim)   # 第一层全连接
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)  # 第二层全连接
        self.fc3 = nn.Linear(hidden_dim, 1)           # 输出层（价值估计）
        
        # 激活函数
        self.relu = nn.ReLU()
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """使用 Xavier 初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, state):
        """
        前向传播
        
        Args:
            state: 状态张量，形状为 (batch_size, state_dim)
        
        Returns:
            value: 状态价值估计，形状为 (batch_size, 1)
        """
        x = self.relu(self.fc1(state))   # 第一层: Linear + ReLU
        x = self.relu(self.fc2(x))       # 第二层: Linear + ReLU
        value = self.fc3(x)              # 输出层: Linear
        return value


# ============================================
# 经验回放缓冲区
# ============================================
class ReplayBuffer:
    """
    经验回放缓冲区：存储轨迹数据用于 PPO 更新
    
    存储内容：
    - states: 状态序列
    - actions: 动作序列
    - rewards: 奖励序列
    - next_states: 下一状态序列
    - dones: 结束标志序列
    - log_probs: 旧策略的动作对数概率
    """
    
    def __init__(self):
        self.clear()
    
    def clear(self):
        """清空缓冲区"""
        self.states = []
        self.actions = []
        self.rewards = []
        self.next_states = []
        self.dones = []
        self.log_probs = []
    
    def add(self, state, action, reward, next_state, done, log_prob):
        """
        添加一条经验到缓冲区
        
        Args:
            state: 当前状态
            action: 执行的动作
            reward: 获得的奖励
            next_state: 下一状态
            done: 是否结束
            log_prob: 动作的对数概率
        """
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.next_states.append(next_state)
        self.dones.append(done)
        self.log_probs.append(log_prob)
    
    def get(self):
        """
        获取缓冲区中的所有数据
        
        Returns:
            包含所有经验的元组
        """
        return (
            np.array(self.states),
            np.array(self.actions),
            np.array(self.rewards),
            np.array(self.next_states),
            np.array(self.dones),
            np.array(self.log_probs)
        )
    
    def __len__(self):
        """返回缓冲区中的经验数量"""
        return len(self.states)


# ============================================
# PPO 算法核心类
# ============================================
class PPO:
    """
    PPO (Proximal Policy Optimization) 算法实现
    
    核心思想：
    1. 收集轨迹数据
    2. 计算优势函数（使用 GAE）
    3. 使用裁剪的目标函数更新策略
    4. 多次迭代更新以提高样本效率
    """
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device(config.DEVICE)
        
        # 创建 Actor 和 Critic 网络
        self.actor = Actor(config.STATE_DIM, config.ACTION_DIM, config.HIDDEN_DIM).to(self.device)
        self.critic = Critic(config.STATE_DIM, config.HIDDEN_DIM).to(self.device)
        
        # 创建优化器
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=config.LR_ACTOR)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=config.LR_CRITIC)
        
        # 创建经验缓冲区
        self.buffer = ReplayBuffer()
        
        # 训练记录
        self.episode_rewards = []
        self.actor_losses = []
        self.critic_losses = []
    
    def select_action(self, state):
        """
        根据当前策略选择动作
        
        Args:
            state: 当前状态 (numpy array)
        
        Returns:
            action: 选择的动作
            log_prob: 动作的对数概率
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            action, log_prob = self.actor.get_action(state_tensor)
        return action, log_prob.cpu().item()
    
    def compute_gae(self, rewards, values, next_values, dones):
        """
        计算广义优势估计 (Generalized Advantage Estimation, GAE)
        
        GAE 公式：
        A_t = δ_t + (γλ)δ_{t+1} + (γλ)^2 δ_{t+2} + ...
        其中 δ_t = r_t + γV(s_{t+1}) - V(s_t)
        
        Args:
            rewards: 奖励序列
            values: 当前状态价值序列
            next_values: 下一状态价值序列
            dones: 结束标志序列
        
        Returns:
            advantages: 优势函数估计
            returns: 回报估计（用于 Critic 更新）
        """
        advantages = []
        gae = 0
        
        # 反向计算 GAE
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                # 最后一个时间步
                next_value = next_values[t]
            else:
                next_value = values[t + 1]
            
            # 计算 TD 误差
            delta = rewards[t] + self.config.GAMMA * next_value * (1 - dones[t]) - values[t]
            
            # 计算 GAE
            gae = delta + self.config.GAMMA * self.config.LAMBDA * (1 - dones[t]) * gae
            advantages.insert(0, gae)
        
        advantages = np.array(advantages)
        returns = advantages + values  # 回报 = 优势 + 价值
        
        return advantages, returns
    
    def update(self):
        """
        使用收集的轨迹数据更新策略和价值网络
        
        这是 PPO 的核心更新逻辑，包括：
        1. 计算优势函数和回报
        2. 多次迭代更新 Actor 和 Critic
        3. 使用裁剪的目标函数防止策略更新过大
        """
        # 获取缓冲区数据
        states, actions, rewards, next_states, dones, old_log_probs = self.buffer.get()
        
        # 转换为张量
        states_tensor = torch.FloatTensor(states).to(self.device)
        actions_tensor = torch.LongTensor(actions).to(self.device)
        old_log_probs_tensor = torch.FloatTensor(old_log_probs).to(self.device)
        
        # 计算当前状态价值和下一状态价值
        with torch.no_grad():
            values = self.critic(states_tensor).cpu().numpy().flatten()
            next_states_tensor = torch.FloatTensor(next_states).to(self.device)
            next_values = self.critic(next_states_tensor).cpu().numpy().flatten()
        
        # 计算优势函数和回报
        advantages, returns = self.compute_gae(rewards, values, next_values, dones)
        
        # 标准化优势函数（有助于训练稳定性）
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        advantages_tensor = torch.FloatTensor(advantages).to(self.device)
        returns_tensor = torch.FloatTensor(returns).to(self.device)
        
        # 记录损失
        total_actor_loss = 0
        total_critic_loss = 0
        
        # PPO 多次迭代更新
        for _ in range(self.config.K_EPOCHS):
            # 随机打乱数据
            indices = np.arange(len(states))
            np.random.shuffle(indices)
            
            # 小批量更新
            for start in range(0, len(states), self.config.BATCH_SIZE):
                end = start + self.config.BATCH_SIZE
                batch_indices = indices[start:end]
                
                # 获取批次数据
                batch_states = states_tensor[batch_indices]
                batch_actions = actions_tensor[batch_indices]
                batch_old_log_probs = old_log_probs_tensor[batch_indices]
                batch_advantages = advantages_tensor[batch_indices]
                batch_returns = returns_tensor[batch_indices]
                
                # ========== Actor 更新 ==========
                # 计算新策略的动作概率
                new_log_probs, entropy = self.actor.evaluate(batch_states, batch_actions)
                
                # 计算概率比率
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                
                # 计算裁剪的目标函数
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.config.EPSILON, 1 + self.config.EPSILON) * batch_advantages
                
                # Actor 损失（最小化负的目标函数，即最大化目标）
                actor_loss = -torch.min(surr1, surr2).mean() - 0.01 * entropy.mean()
                
                # 更新 Actor
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                # 梯度裁剪（防止梯度爆炸）
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                self.actor_optimizer.step()
                
                # ========== Critic 更新 ==========
                # 计算当前价值估计
                current_values = self.critic(batch_states).squeeze()
                
                # Critic 损失（MSE 损失）
                critic_loss = nn.MSELoss()(current_values, batch_returns)
                
                # 更新 Critic
                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                self.critic_optimizer.step()
                
                # 累加损失
                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
        
        # 计算平均损失
        num_updates = self.config.K_EPOCHS * (len(states) // self.config.BATCH_SIZE + 1)
        avg_actor_loss = total_actor_loss / num_updates
        avg_critic_loss = total_critic_loss / num_updates
        
        # 清空缓冲区
        self.buffer.clear()
        
        return avg_actor_loss, avg_critic_loss
    
    def save(self, path):
        """保存模型"""
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
        }, path)
    
    def load(self, path):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])


# ============================================
# 训练函数
# ============================================
def train():
    """
    PPO 训练主函数
    
    训练流程：
    1. 初始化环境和 PPO 智能体
    2. 收集轨迹数据
    3. 定期更新策略
    4. 记录和可视化训练结果
    """
    # 创建配置
    config = Config()
    
    # 设置随机种子
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    
    # 创建环境
    env = gym.make(config.ENV_NAME)
    env.reset(seed=config.SEED)
    
    # 创建 PPO 智能体
    agent = PPO(config)
    
    # 训练记录
    episode_rewards = []
    actor_losses = []
    critic_losses = []
    
    # 用于计算滑动平均奖励
    reward_window = deque(maxlen=100)
    
    # 记录训练开始时间
    start_time = time.time()
    
    print("=" * 60)
    print("PPO 训练开始")
    print(f"环境: {config.ENV_NAME}")
    print(f"设备: {config.DEVICE}")
    print(f"最大回合数: {config.MAX_EPISODES}")
    print("=" * 60)
    print(f"{'Episode':<10} {'Reward':<12} {'Avg Reward':<12} {'Actor Loss':<12} {'Critic Loss':<12} {'Time (s)':<10}")
    print("-" * 60)
    
    # 训练循环
    for episode in range(1, config.MAX_EPISODES + 1):
        # 重置环境
        state, _ = env.reset()
        episode_reward = 0
        
        # 收集一条轨迹
        while True:
            # 选择动作
            action, log_prob = agent.select_action(state)
            
            # 执行动作
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # 存储经验
            agent.buffer.add(state, action, reward, next_state, done, log_prob)
            
            episode_reward += reward
            state = next_state
            
            # 检查是否结束
            if done:
                break
            
            # 当缓冲区满时进行更新
            if len(agent.buffer) >= config.BUFFER_SIZE:
                actor_loss, critic_loss = agent.update()
                actor_losses.append(actor_loss)
                critic_losses.append(critic_loss)
        
        # 记录奖励
        episode_rewards.append(episode_reward)
        reward_window.append(episode_reward)
        avg_reward = np.mean(reward_window)
        
        # 如果缓冲区还有数据，进行更新
        if len(agent.buffer) > 0:
            actor_loss, critic_loss = agent.update()
            actor_losses.append(actor_loss)
            critic_losses.append(critic_loss)
        else:
            actor_loss = actor_losses[-1] if actor_losses else 0
            critic_loss = critic_losses[-1] if critic_losses else 0
        
        # 定期打印训练信息
        if episode % config.PRINT_INTERVAL == 0:
            elapsed_time = time.time() - start_time
            print(f"{episode:<10} {episode_reward:<12.2f} {avg_reward:<12.2f} {actor_loss:<12.4f} {critic_loss:<12.4f} {elapsed_time:<10.1f}")
        
        # 定期保存模型
        if episode % config.SAVE_INTERVAL == 0:
            agent.save(f'ppo_model_episode_{episode}.pth')
        
        # 检查是否收敛（LunarLander-v2 的解决标准是 100 回合平均奖励 >= 200）
        if len(reward_window) == 100 and avg_reward >= 200:
            print(f"\n环境已解决！回合 {episode}, 平均奖励: {avg_reward:.2f}")
            break
    
    # 训练结束
    total_time = time.time() - start_time
    env.close()
    
    # 保存最终模型
    agent.save('ppo_model_final.pth')
    
    # 绘制训练曲线
    plot_training_curves(episode_rewards, actor_losses, critic_losses)
    
    # 输出训练结果
    print("\n" + "=" * 60)
    print("训练完成!")
    print(f"总训练时间: {total_time:.2f} 秒 ({total_time/60:.2f} 分钟)")
    print(f"总回合数: {len(episode_rewards)}")
    print(f"最后 10 回合平均奖励: {np.mean(episode_rewards[-10:]):.2f}")
    print(f"最后 100 回合平均奖励: {np.mean(episode_rewards[-100:]):.2f}" if len(episode_rewards) >= 100 else "")
    print(f"最高奖励: {np.max(episode_rewards):.2f}")
    print("=" * 60)
    
    return agent, episode_rewards


# ============================================
# 绘图函数
# ============================================
def plot_training_curves(rewards, actor_losses, critic_losses):
    """
    绘制训练曲线图
    
    包括：
    1. 回合奖励曲线
    2. Actor 损失曲线
    3. Critic 损失曲线
    """
    # 创建图形
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    
    # 绘制奖励曲线
    ax1 = axes[0]
    ax1.plot(rewards, alpha=0.3, color='blue', label='Raw Reward')
    # 绘制滑动平均
    if len(rewards) >= 10:
        smoothed = np.convolve(rewards, np.ones(10)/10, mode='valid')
        ax1.plot(range(9, len(rewards)), smoothed, color='red', label='10-Episode Moving Average')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward')
    ax1.set_title('Training Reward Curve')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 绘制 Actor 损失曲线
    ax2 = axes[1]
    ax2.plot(actor_losses, color='green', alpha=0.7)
    ax2.set_xlabel('Update Step')
    ax2.set_ylabel('Actor Loss')
    ax2.set_title('Actor Network Loss')
    ax2.grid(True, alpha=0.3)
    
    # 绘制 Critic 损失曲线
    ax3 = axes[2]
    ax3.plot(critic_losses, color='orange', alpha=0.7)
    ax3.set_xlabel('Update Step')
    ax3.set_ylabel('Critic Loss')
    ax3.set_title('Critic Network Loss')
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=150, bbox_inches='tight')
    print("\n训练曲线图已保存为: training_curves.png")
    plt.close()


# ============================================
# 评估函数
# ============================================
def evaluate(agent, num_episodes=10, render=False):
    """
    评估训练好的智能体
    
    Args:
        agent: 训练好的 PPO 智能体
        num_episodes: 评估回合数
        render: 是否渲染环境
    
    Returns:
        平均奖励
    """
    config = agent.config
    env = gym.make(config.ENV_NAME, render_mode='human' if render else None)
    
    eval_rewards = []
    
    print("\n" + "=" * 60)
    print("开始评估")
    print("=" * 60)
    
    for episode in range(1, num_episodes + 1):
        state, _ = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            # 使用训练好的策略选择动作（确定性策略）
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(config.DEVICE)
            with torch.no_grad():
                action_probs = agent.actor(state_tensor)
                action = torch.argmax(action_probs, dim=-1).item()  # 选择概率最高的动作
            
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward
        
        eval_rewards.append(episode_reward)
        print(f"评估回合 {episode}/{num_episodes}: 奖励 = {episode_reward:.2f}")
    
    env.close()
    
    avg_reward = np.mean(eval_rewards)
    print(f"\n评估完成! 平均奖励: {avg_reward:.2f}")
    print("=" * 60)
    
    return avg_reward


# ============================================
# 主程序入口
# ============================================
if __name__ == '__main__':
    # 设置 Matplotlib 后端（避免在某些环境下出错）
    plt.switch_backend('Agg')
    
    # 开始训练
    agent, rewards = train()
    
    # 评估训练好的模型
    print("\n正在评估训练好的模型...")
    evaluate(agent, num_episodes=10, render=False)
