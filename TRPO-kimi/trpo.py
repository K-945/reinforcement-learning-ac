"""
TRPO (Trust Region Policy Optimization) 算法实现

该代码实现了完整的 TRPO 算法，包含：
- 策略网络 (Policy Network) 和价值网络 (Value Network)
- KL 散度计算
- 共轭梯度法 (Conjugate Gradient) 用于近似计算 H^{-1}g
- 线性搜索 (Line Search) 确保满足 KL 散度约束
- GAE (Generalized Advantage Estimation) 用于优势估计

环境要求: CartPole-v1 (gymnasium)
运行设备: CPU
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gymnasium as gym
from typing import Tuple, List, Dict
import time


# 设置设备为 CPU
device = torch.device("cpu")


class PolicyNetwork(nn.Module):
    """策略网络：输出动作的概率分布"""
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64):
        super(PolicyNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        return self.fc3(x)
    
    def get_action(self, state: np.ndarray, deterministic: bool = False) -> Tuple[int, torch.Tensor]:
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
        logits = self.forward(state_tensor)
        probs = F.softmax(logits, dim=-1)
        
        if deterministic:
            action = torch.argmax(probs, dim=-1)
        else:
            dist = torch.distributions.Categorical(probs)
            action = dist.sample()
        
        log_prob = torch.log(probs.squeeze(0)[action] + 1e-10)
        return action.item(), log_prob
    
    def get_log_prob(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        logits = self.forward(states)
        probs = F.softmax(logits, dim=-1)
        return torch.log(probs.gather(1, actions.unsqueeze(1)).squeeze(1) + 1e-10)


class ValueNetwork(nn.Module):
    """价值网络：估计状态价值函数 V(s)"""
    def __init__(self, state_dim: int, hidden_dim: int = 64):
        super(ValueNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        return self.fc3(x).squeeze(-1)


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    gamma: float = 0.99,
    lambda_: float = 0.95
) -> Tuple[np.ndarray, np.ndarray]:
    """计算 GAE (Generalized Advantage Estimation)"""
    advantages = np.zeros_like(rewards)
    last_advantage = 0
    
    for t in reversed(range(len(rewards))):
        if t == len(rewards) - 1:
            next_value = 0
        else:
            next_value = values[t + 1]
        
        delta = rewards[t] + gamma * next_value * (1 - dones[t]) - values[t]
        advantages[t] = delta + gamma * lambda_ * (1 - dones[t]) * last_advantage
        last_advantage = advantages[t]
    
    returns = advantages + values
    return advantages, returns


def flat_grad(grads: List[torch.Tensor]) -> torch.Tensor:
    """将梯度列表展平为一维张量"""
    return torch.cat([g.contiguous().view(-1) for g in grads])


def flat_params(model: nn.Module) -> torch.Tensor:
    """将模型参数展平为一维张量"""
    return torch.cat([p.contiguous().view(-1) for p in model.parameters()])


def set_flat_params(model: nn.Module, flat_params_tensor: torch.Tensor):
    """用展平的参数设置模型参数"""
    prev_ind = 0
    for param in model.parameters():
        flat_size = param.numel()
        param.data.copy_(flat_params_tensor[prev_ind:prev_ind + flat_size].view(param.size()))
        prev_ind += flat_size


def conjugate_gradient(
    f_Ax,
    b: torch.Tensor,
    max_iters: int = 10,
    residual_tol: float = 1e-10
) -> torch.Tensor:
    """共轭梯度法求解 Ax = b"""
    x = torch.zeros_like(b)
    r = b.clone()
    p = b.clone()
    rdotr = torch.dot(r, r)
    
    for i in range(max_iters):
        Ap = f_Ax(p)
        alpha = rdotr / (torch.dot(p, Ap) + 1e-8)
        x += alpha * p
        r -= alpha * Ap
        new_rdotr = torch.dot(r, r)
        
        if new_rdotr < residual_tol:
            break
        
        beta = new_rdotr / (rdotr + 1e-8)
        p = r + beta * p
        rdotr = new_rdotr
    
    return x


class TRPO:
    """TRPO 算法主类"""
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 64,
        gamma: float = 0.99,
        lambda_: float = 0.95,
        max_kl: float = 0.01,
        damping: float = 0.1,
        cg_iters: int = 10,
        line_search_iters: int = 10,
        value_lr: float = 3e-4,
        value_iters: int = 5
    ):
        self.gamma = gamma
        self.lambda_ = lambda_
        self.max_kl = max_kl
        self.damping = damping
        self.cg_iters = cg_iters
        self.line_search_iters = line_search_iters
        self.value_iters = value_iters
        
        self.policy = PolicyNetwork(state_dim, action_dim, hidden_dim).to(device)
        self.value_net = ValueNetwork(state_dim, hidden_dim).to(device)
        self.value_optimizer = torch.optim.Adam(self.value_net.parameters(), lr=value_lr)
        
    def collect_trajectories(self, env: gym.Env, num_steps: int = 2048) -> Dict:
        """收集轨迹数据"""
        states, actions, rewards, dones = [], [], [], []
        state, _ = env.reset()
        episode_rewards = []
        current_episode_reward = 0
        
        for _ in range(num_steps):
            action, _ = self.policy.get_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            dones.append(float(done))
            
            current_episode_reward += reward
            
            if done:
                episode_rewards.append(current_episode_reward)
                current_episode_reward = 0
                state, _ = env.reset()
            else:
                state = next_state
        
        if current_episode_reward > 0:
            episode_rewards.append(current_episode_reward)
        
        return {
            'states': np.array(states),
            'actions': np.array(actions),
            'rewards': np.array(rewards),
            'dones': np.array(dones),
            'episode_rewards': episode_rewards
        }
    
    def compute_surrogate_loss(self, states, actions, advantages, old_log_probs):
        """计算替代损失"""
        log_probs = self.policy.get_log_prob(states, actions)
        ratio = torch.exp(log_probs - old_log_probs)
        return (ratio * advantages).mean()
    
    def compute_kl(self, states, old_logits):
        """计算 KL(old || new)"""
        with torch.no_grad():
            old_probs = F.softmax(old_logits, dim=-1)
        logits = self.policy(states)
        log_probs = F.log_softmax(logits, dim=-1)
        kl = (old_probs * (torch.log(old_probs + 1e-10) - log_probs)).sum(dim=-1).mean()
        return kl
    
    def fisher_vector_product(self, p, states, old_logits):
        """计算 Fisher 向量积"""
        self.policy.zero_grad()
        kl = self.compute_kl(states, old_logits)
        grads = torch.autograd.grad(kl, self.policy.parameters(), create_graph=True, retain_graph=True)
        flat_grad_kl = flat_grad(grads)
        kl_p = (flat_grad_kl * p).sum()
        grads_p = torch.autograd.grad(kl_p, self.policy.parameters(), retain_graph=True)
        fisher_p = flat_grad(grads_p)
        return fisher_p + self.damping * p
    
    def update_policy(self, states, actions, advantages, old_log_probs, old_logits):
        """使用 TRPO 更新策略"""
        old_params = flat_params(self.policy).clone()
        
        # 计算策略梯度
        self.policy.zero_grad()
        surrogate_loss = self.compute_surrogate_loss(states, actions, advantages, old_log_probs)
        loss = -surrogate_loss
        loss.backward()
        
        policy_grad = flat_grad([p.grad for p in self.policy.parameters()])
        
        if policy_grad.norm() < 1e-8:
            return 0.0, False
        
        # 共轭梯度法
        step_dir = conjugate_gradient(
            lambda p: self.fisher_vector_product(p, states, old_logits),
            policy_grad,
            max_iters=self.cg_iters
        )
        
        # 计算步长
        shs = 0.5 * (step_dir * self.fisher_vector_product(step_dir, states, old_logits)).sum()
        lm = torch.sqrt(shs / self.max_kl)
        full_step = step_dir / (lm + 1e-8)
        
        # 线性搜索
        success = False
        kl_div = 0.0
        
        for i in range(self.line_search_iters):
            new_params = old_params + (0.9 ** i) * full_step
            set_flat_params(self.policy, new_params)
            
            with torch.no_grad():
                kl_div = self.compute_kl(states, old_logits).item()
            
            new_surrogate = self.compute_surrogate_loss(states, actions, advantages, old_log_probs)
            
            if kl_div <= self.max_kl and new_surrogate >= surrogate_loss:
                success = True
                break
        
        if not success:
            set_flat_params(self.policy, old_params)
        
        return kl_div, success
    
    def update_value_function(self, states, returns):
        """更新价值函数"""
        total_loss = 0.0
        for _ in range(self.value_iters):
            self.value_optimizer.zero_grad()
            values = self.value_net(states)
            loss = F.mse_loss(values, returns)
            loss.backward()
            self.value_optimizer.step()
            total_loss += loss.item()
        return total_loss / self.value_iters
    
    def train_step(self, trajectories: Dict) -> Dict:
        """执行一次训练步骤"""
        states = torch.FloatTensor(trajectories['states']).to(device)
        actions = torch.LongTensor(trajectories['actions']).to(device)
        rewards = trajectories['rewards']
        dones = trajectories['dones']
        
        # 计算价值估计
        with torch.no_grad():
            values = self.value_net(states).cpu().numpy()
        
        # 计算 GAE
        advantages, returns = compute_gae(rewards, values, dones, self.gamma, self.lambda_)
        advantages = torch.FloatTensor(advantages).to(device)
        returns = torch.FloatTensor(returns).to(device)
        
        # 标准化优势
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # 计算旧策略的对数概率和 logits
        with torch.no_grad():
            old_log_probs = self.policy.get_log_prob(states, actions)
            old_logits = self.policy(states)
        
        # 更新价值函数
        value_loss = self.update_value_function(states, returns)
        
        # 更新策略
        kl_div, policy_success = self.update_policy(states, actions, advantages, old_log_probs, old_logits)
        
        avg_reward = np.mean(trajectories['episode_rewards']) if trajectories['episode_rewards'] else 0
        
        return {
            'avg_reward': avg_reward,
            'kl_div': kl_div,
            'value_loss': value_loss,
            'policy_success': policy_success
        }
    
    def evaluate(self, env: gym.Env, num_episodes: int = 10) -> float:
        """评估策略"""
        total_rewards = []
        for _ in range(num_episodes):
            state, _ = env.reset()
            episode_reward = 0
            done = False
            while not done:
                with torch.no_grad():
                    action, _ = self.policy.get_action(state, deterministic=True)
                state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                episode_reward += reward
            total_rewards.append(episode_reward)
        return np.mean(total_rewards)


def train_trpo(
    env_name: str = 'CartPole-v1',
    max_iterations: int = 150,
    steps_per_iter: int = 2048,
    hidden_dim: int = 64
):
    """训练 TRPO 算法"""
    print("=" * 60)
    print("TRPO (Trust Region Policy Optimization) 训练开始")
    print("=" * 60)
    
    env = gym.make(env_name)
    eval_env = gym.make(env_name)
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    print(f"环境: {env_name}")
    print(f"状态维度: {state_dim}, 动作维度: {action_dim}")
    print(f"设备: {device}")
    print("-" * 60)
    
    # 使用原始 TRPO 超参数
    agent = TRPO(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=hidden_dim,
        gamma=0.99,
        lambda_=0.95,
        max_kl=0.01,
        damping=0.1,
        cg_iters=10,
        line_search_iters=10,
        value_lr=3e-4,
        value_iters=5
    )
    
    print(f"超参数配置:")
    print(f"  隐藏层维度: {hidden_dim}")
    print(f"  每次迭代步数: {steps_per_iter}")
    print(f"  最大 KL: {agent.max_kl}")
    print(f"  GAE lambda: {agent.lambda_}")
    print(f"  折扣因子 gamma: {agent.gamma}")
    print("-" * 60)
    
    start_time = time.time()
    best_reward = -float('inf')
    
    print(f"\n{'Iteration':<12} {'Avg Reward':<15} {'KL Div':<12} {'Value Loss':<15} {'Time (s)':<10}")
    print("-" * 70)
    
    for iteration in range(max_iterations):
        iter_start = time.time()
        
        trajectories = agent.collect_trajectories(env, steps_per_iter)
        stats = agent.train_step(trajectories)
        
        iter_time = time.time() - iter_start
        
        print(f"{iteration + 1:<12} {stats['avg_reward']:<15.2f} {stats['kl_div']:<12.6f} "
              f"{stats['value_loss']:<15.6f} {iter_time:<10.2f}")
        
        if stats['avg_reward'] > best_reward:
            best_reward = stats['avg_reward']
        
        if stats['avg_reward'] >= 500:
            print(f"\n✓ 算法已收敛！平均奖励达到 {stats['avg_reward']:.2f}")
            break
    
    total_time = time.time() - start_time
    
    print("-" * 70)
    print(f"\n训练完成！总耗时: {total_time:.2f} 秒")
    print(f"最佳平均奖励: {best_reward:.2f}")
    
    print("\n" + "=" * 60)
    print("最终评估 (10 轮测试)")
    print("=" * 60)
    
    eval_rewards = []
    for i in range(10):
        reward = agent.evaluate(eval_env, num_episodes=1)
        eval_rewards.append(reward)
        print(f"测试 {i + 1}: {reward:.2f}")
    
    avg_eval_reward = np.mean(eval_rewards)
    std_eval_reward = np.std(eval_rewards)
    
    print("-" * 60)
    print(f"平均得分: {avg_eval_reward:.2f} ± {std_eval_reward:.2f}")
    print("=" * 60)
    
    print("\n" + "=" * 60)
    print("执行报告")
    print("=" * 60)
    print(f"算法: Trust Region Policy Optimization (TRPO)")
    print(f"环境: {env_name}")
    print(f"训练迭代次数: {iteration + 1}")
    print(f"总训练时间: {total_time:.2f} 秒 ({total_time / 60:.2f} 分钟)")
    print(f"最终评估平均奖励: {avg_eval_reward:.2f}")
    print(f"最终评估标准差: {std_eval_reward:.2f}")
    print(f"收敛状态: {'已收敛 ✓' if avg_eval_reward >= 450 else '未完全收敛'}")
    print("=" * 60)
    
    env.close()
    eval_env.close()
    
    return agent, avg_eval_reward


if __name__ == "__main__":
    agent, final_reward = train_trpo()
