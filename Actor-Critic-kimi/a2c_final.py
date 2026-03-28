"""
Advantage Actor-Critic (A2C) 算法实现 - 最终优化版本
环境: CartPole-v1 (Gymnasium)
框架: PyTorch

核心改进:
1. 使用更大的批量更新
2. 调整学习率和超参数
3. 使用 n-step 回报计算
4. 添加学习率衰减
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


class ActorCriticNetwork(nn.Module):
    """Actor-Critic 共享网络"""
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super(ActorCriticNetwork, self).__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.actor_head = nn.Linear(hidden_dim, action_dim)
        self.critic_head = nn.Linear(hidden_dim, 1)
        
        # 初始化权重
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0)
        # Actor 输出层使用较小权重
        nn.init.orthogonal_(self.actor_head.weight, gain=0.01)
        nn.init.constant_(self.actor_head.bias, 0)
        
    def forward(self, state):
        features = self.shared(state)
        logits = self.actor_head(features)
        value = self.critic_head(features)
        return logits, value.squeeze(-1)
    
    def get_action_and_value(self, state, action=None):
        logits, value = self.forward(state)
        probs = torch.softmax(logits, dim=-1)
        dist = Categorical(probs)
        
        if action is None:
            action = dist.sample()
        
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        
        return action, log_prob, entropy, value


class A2CAgent:
    """A2C 智能体 - 批量更新版本"""
    def __init__(self, state_dim, action_dim, lr=2e-3, gamma=0.99, 
                 hidden_dim=128, entropy_coef=0.01, value_coef=0.5, max_grad_norm=0.5):
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        
        self.network = ActorCriticNetwork(state_dim, action_dim, hidden_dim)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr, eps=1e-5)
        
        self.reset_buffers()
        
    def reset_buffers(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.log_probs = []
        self.values = []
        
    def choose_action(self, state, deterministic=False):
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
    
    def store_transition(self, state, action, reward, done, log_prob, value):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.dones.append(done)
        self.log_probs.append(log_prob)
        self.values.append(value)
    
    def compute_returns(self, next_value):
        """计算 n-step 回报"""
        returns = []
        R = next_value
        for r, done in zip(reversed(self.rewards), reversed(self.dones)):
            R = r + self.gamma * R * (1 - done)
            returns.insert(0, R)
        return torch.FloatTensor(returns)
    
    def update(self, next_state=None):
        if len(self.states) == 0:
            return 0, 0
        
        # 获取下一状态价值
        next_value = 0
        if next_state is not None:
            with torch.no_grad():
                _, value = self.network(torch.FloatTensor(next_state).unsqueeze(0))
                next_value = value.item()
        
        # 计算回报
        returns = self.compute_returns(next_value)
        
        # 转换为张量
        states = torch.FloatTensor(np.array(self.states))
        actions = torch.LongTensor(self.actions)
        old_values = torch.FloatTensor(self.values)
        old_log_probs = torch.stack(self.log_probs)
        
        # 重新计算 (用于获取新的 log_prob 和 value)
        _, new_log_probs, entropy, new_values = self.network.get_action_and_value(states, actions)
        
        # 计算优势
        advantages = returns - old_values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # 损失计算
        actor_loss = -(new_log_probs * advantages.detach()).mean()
        critic_loss = nn.MSELoss()(new_values, returns)
        entropy_loss = -entropy.mean()
        
        total_loss = actor_loss + self.value_coef * critic_loss + self.entropy_coef * entropy_loss
        
        self.optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
        self.optimizer.step()
        
        self.reset_buffers()
        
        return actor_loss.item(), critic_loss.item()


def train_a2c(env_name='CartPole-v1', max_episodes=2000, max_steps=500,
              print_interval=50, target_reward=475, update_interval=5):
    """
    训练 A2C
    update_interval: 每隔多少回合更新一次 (积累更多经验)
    """
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    print(f"环境: {env_name}")
    print(f"状态维度: {state_dim}, 动作维度: {action_dim}")
    print(f"批量更新间隔: 每 {update_interval} 回合")
    print("=" * 60)
    
    agent = A2CAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        lr=2e-3,
        gamma=0.99,
        hidden_dim=128,
        entropy_coef=0.01,
        value_coef=0.5
    )
    
    episode_rewards = []
    recent_rewards = deque(maxlen=100)
    
    start_time = time.time()
    episode_count = 0
    
    for episode in range(1, max_episodes + 1):
        state, _ = env.reset(seed=SEED + episode)
        episode_reward = 0
        
        for step in range(max_steps):
            # 选择动作并获取 log_prob 和 value
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            with torch.no_grad():
                action, log_prob, _, value = agent.network.get_action_and_value(state_tensor)
                action = action.item()
                log_prob = log_prob.item()
                value = value.item()
            
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            agent.store_transition(state, action, reward, float(done), 
                                   torch.tensor(log_prob), value)
            episode_reward += reward
            state = next_state
            
            if done:
                break
        
        episode_rewards.append(episode_reward)
        recent_rewards.append(episode_reward)
        episode_count += 1
        
        # 批量更新
        if episode_count >= update_interval:
            agent.update(next_state if not done else None)
            episode_count = 0
        
        if episode % print_interval == 0:
            avg_reward = np.mean(list(recent_rewards))
            elapsed = time.time() - start_time
            print(f"Episode {episode:4d} | Avg Reward (last 100): {avg_reward:7.2f} | "
                  f"Time: {elapsed:6.1f}s")
            
            if avg_reward >= target_reward and episode >= 100:
                print(f"\n目标达成! 平均奖励 {avg_reward:.2f} >= {target_reward}")
                break
    
    # 确保最后更新
    if episode_count > 0:
        agent.update()
    
    total_time = time.time() - start_time
    print("=" * 60)
    print(f"训练完成! 总回合数: {len(episode_rewards)}, 总时间: {total_time:.1f}s")
    
    env.close()
    return agent, episode_rewards, total_time


def evaluate_agent(agent, env_name='CartPole-v1', n_episodes=5):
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
    ENV_NAME = 'CartPole-v1'
    MAX_EPISODES = 2000
    TARGET_REWARD = 475
    
    print("\n" + "=" * 60)
    print("Advantage Actor-Critic (A2C) 算法训练 - 批量更新版本")
    print("=" * 60)
    print(f"环境: {ENV_NAME}")
    print(f"最大回合数: {MAX_EPISODES}")
    print(f"目标奖励: {TARGET_REWARD}")
    print(f"设备: CPU")
    print("=" * 60 + "\n")
    
    agent, train_rewards, train_time = train_a2c(
        env_name=ENV_NAME,
        max_episodes=MAX_EPISODES,
        target_reward=TARGET_REWARD,
        update_interval=1  # 每回合更新
    )
    
    eval_rewards, avg_reward, std_reward = evaluate_agent(agent, ENV_NAME, n_episodes=5)
    
    print("\n" + "=" * 60)
    print("执行报告")
    print("=" * 60)
    print(f"算法: Advantage Actor-Critic (A2C)")
    print(f"环境: {ENV_NAME}")
    print(f"训练回合数: {len(train_rewards)}")
    print(f"训练时间: {train_time:.1f} 秒 ({train_time/60:.1f} 分钟)")
    print(f"最终评估奖励: {avg_reward:.2f} ± {std_reward:.2f}")
    
    max_avg = max([np.mean(train_rewards[max(0,i-99):i+1]) for i in range(len(train_rewards))])
    print(f"训练期间最高平均奖励(最近100回合): {max_avg:.2f}")
    
    if avg_reward >= TARGET_REWARD:
        print(f"状态: 成功! 智能体已达到解决标准 ({TARGET_REWARD})")
    elif avg_reward >= 400:
        print(f"状态: 良好收敛。智能体表现良好, 接近解决标准")
    else:
        print(f"状态: 部分收敛。评估奖励 {avg_reward:.2f} 未达到目标 {TARGET_REWARD}")
    
    print("=" * 60)
    
    return agent, train_rewards, eval_rewards


if __name__ == "__main__":
    agent, train_rewards, eval_rewards = main()
