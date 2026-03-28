"""
TRPO (Trust Region Policy Optimization) 完整实现
基于 PyTorch 的底层实现，适配 CartPole-v1 环境
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np
import gymnasium as gym
import time

device = torch.device("cpu")


class PolicyNetwork(nn.Module):
    """策略网络：输出动作概率分布"""
    
    def __init__(self, state_dim, action_dim, hidden_dim=64):
        super(PolicyNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        
    def forward(self, x):
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        x = self.fc3(x)
        return F.softmax(x, dim=-1)


class ValueNetwork(nn.Module):
    """价值网络：估计状态价值"""
    
    def __init__(self, state_dim, hidden_dim=64):
        super(ValueNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)
        
    def forward(self, x):
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        return self.fc3(x)


def compute_gae(rewards, values, dones, gamma=0.99, lam=0.95):
    """
    计算广义优势估计 (GAE)
    """
    advantages = []
    gae = 0
    values_list = list(values) + [0]
    
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * values_list[t + 1] * (1 - dones[t]) - values_list[t]
        gae = delta + gamma * lam * (1 - dones[t]) * gae
        advantages.insert(0, gae)
    
    advantages = torch.tensor(advantages, dtype=torch.float32, device=device)
    returns = advantages + torch.tensor(values, dtype=torch.float32, device=device)
    
    return advantages, returns


def flat_grad(grads):
    """将梯度展平为一维向量"""
    return torch.cat([g.view(-1) for g in grads if g is not None])


def get_flat_params(model):
    """获取模型参数的展平形式"""
    return torch.cat([p.data.view(-1) for p in model.parameters()])


def set_flat_params(model, flat_params):
    """将展平的参数设置回模型"""
    prev_ind = 0
    for param in model.parameters():
        flat_size = int(np.prod(list(param.size())))
        param.data.copy_(flat_params[prev_ind:prev_ind + flat_size].view(param.size()))
        prev_ind += flat_size


def collect_trajectories(env, policy, value_net, num_steps=2048):
    """
    收集轨迹数据
    同时存储完整的动作概率分布，确保 old policy 真正"冻结"
    """
    states = []
    actions = []
    rewards = []
    dones = []
    log_probs = []
    values = []
    action_probs = []
    
    state, _ = env.reset()
    
    for _ in range(num_steps):
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
        
        with torch.no_grad():
            probs = policy(state_tensor)
            dist = Categorical(probs)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            value = value_net(state_tensor)
        
        next_state, reward, terminated, truncated, _ = env.step(action.item())
        done = terminated or truncated
        
        states.append(state)
        actions.append(action.item())
        rewards.append(reward)
        dones.append(float(done))
        log_probs.append(log_prob.item())
        values.append(value.item())
        action_probs.append(probs.squeeze().cpu().numpy())
        
        if done:
            state, _ = env.reset()
        else:
            state = next_state
    
    return {
        'states': np.array(states),
        'actions': np.array(actions),
        'rewards': np.array(rewards),
        'dones': np.array(dones),
        'log_probs': np.array(log_probs),
        'values': np.array(values),
        'action_probs': np.array(action_probs)
    }


def compute_kl(policy, states, old_probs):
    """
    计算新旧策略之间的 KL 散度
    KL(p_old || p_new) = sum(p_old * log(p_old / p_new))
    """
    new_probs = policy(states)
    kl = (old_probs * (torch.log(old_probs + 1e-10) - torch.log(new_probs + 1e-10))).sum(dim=1).mean()
    return kl


def hessian_vector_product(policy, states, old_probs, vector, damping=0.1):
    """
    计算 KL 散度的 Hessian 矩阵与向量的乘积
    """
    kl = compute_kl(policy, states, old_probs)
    
    grads = torch.autograd.grad(kl, policy.parameters(), create_graph=True)
    flat_grad_kl = flat_grad(grads)
    
    grad_vector_product = torch.dot(flat_grad_kl, vector)
    
    hvp = torch.autograd.grad(grad_vector_product, policy.parameters(), retain_graph=True)
    flat_hvp = flat_grad(hvp)
    
    return flat_hvp + damping * vector


def conjugate_gradient(policy, states, old_probs, b, nsteps=10, damping=0.1):
    """
    共轭梯度法：求解 Hx = b，返回 x ≈ H^{-1}b
    """
    x = torch.zeros_like(b)
    r = b.clone()
    p = b.clone()
    rdotr = torch.dot(r, r)
    
    for i in range(nsteps):
        Hp = hessian_vector_product(policy, states, old_probs, p, damping)
        alpha = rdotr / (torch.dot(p, Hp) + 1e-8)
        x += alpha * p
        r -= alpha * Hp
        new_rdotr = torch.dot(r, r)
        if new_rdotr < 1e-10:
            break
        beta = new_rdotr / rdotr
        p = r + beta * p
        rdotr = new_rdotr
    
    return x


def update_value_network(value_net, optimizer, states, returns, epochs=5, batch_size=64):
    """
    更新价值网络
    """
    dataset_size = len(states)
    total_loss = 0
    count = 0
    
    for _ in range(epochs):
        indices = np.random.permutation(dataset_size)
        
        for start in range(0, dataset_size, batch_size):
            end = min(start + batch_size, dataset_size)
            batch_indices = indices[start:end]
            
            batch_states = torch.FloatTensor(states[batch_indices]).to(device)
            batch_returns = torch.FloatTensor(returns[batch_indices]).to(device)
            
            optimizer.zero_grad()
            values_pred = value_net(batch_states).squeeze()
            loss = F.mse_loss(values_pred, batch_returns)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            count += 1
    
    return total_loss / count


def train_trpo(env_name='CartPole-v1', max_iterations=100, num_steps=2048,
               gamma=0.99, lam=0.95, max_kl=0.01, damping=0.1,
               value_lr=0.01, hidden_dim=64, cg_iters=10):
    """
    TRPO 训练主函数
    """
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    policy = PolicyNetwork(state_dim, action_dim, hidden_dim).to(device)
    value_net = ValueNetwork(state_dim, hidden_dim).to(device)
    value_optimizer = torch.optim.Adam(value_net.parameters(), lr=value_lr)
    
    reward_history = []
    kl_history = []
    loss_history = []
    
    start_time = time.time()
    
    print("=" * 70)
    print(f"TRPO Training on {env_name}")
    print(f"State Dim: {state_dim}, Action Dim: {action_dim}")
    print("=" * 70)
    print(f"{'Iteration':<10} {'Reward':<12} {'KL Div':<12} {'Value Loss':<12} {'Time(s)':<10}")
    print("-" * 70)
    
    for iteration in range(max_iterations):
        data = collect_trajectories(env, policy, value_net, num_steps)
        
        states = torch.FloatTensor(data['states']).to(device)
        actions = torch.LongTensor(data['actions']).to(device)
        rewards = data['rewards']
        dones = data['dones']
        old_log_probs = torch.FloatTensor(data['log_probs']).to(device)
        values = data['values']
        old_probs = torch.FloatTensor(data['action_probs']).to(device)
        
        advantages, returns = compute_gae(rewards, values, dones, gamma, lam)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        probs = policy(states)
        dist = Categorical(probs)
        log_probs = dist.log_prob(actions)
        
        ratio = torch.exp(log_probs - old_log_probs)
        surrogate_loss = (ratio * advantages).mean()
        
        grads = torch.autograd.grad(surrogate_loss, policy.parameters())
        policy_gradient = flat_grad(grads)
        
        step_direction = conjugate_gradient(policy, states, old_probs, policy_gradient, cg_iters, damping)
        
        shs = 0.5 * torch.dot(step_direction, 
                              hessian_vector_product(policy, states, old_probs, step_direction, damping))
        step_length = torch.sqrt(2 * max_kl / (shs + 1e-8))
        full_step = step_length * step_direction
        
        old_params = get_flat_params(policy)
        
        success = False
        final_kl = 0.0
        
        for stepfrac in [0.5 ** i for i in range(10)]:
            new_params = old_params + stepfrac * full_step
            set_flat_params(policy, new_params)
            
            with torch.no_grad():
                new_probs = policy(states)
                kl = (old_probs * (torch.log(old_probs + 1e-10) - 
                     torch.log(new_probs + 1e-10))).sum(dim=1).mean()
                
                new_dist = Categorical(new_probs)
                new_log_probs = new_dist.log_prob(actions)
                new_ratio = torch.exp(new_log_probs - old_log_probs)
                new_surrogate = (new_ratio * advantages).mean()
            
            if kl <= max_kl and new_surrogate >= surrogate_loss.item():
                success = True
                final_kl = kl.item()
                break
        
        if not success:
            set_flat_params(policy, old_params)
            final_kl = 0.0
        
        value_loss = update_value_network(value_net, value_optimizer, 
                                          data['states'], returns.cpu().numpy())
        
        episode_rewards = []
        episode_reward = 0
        for r, d in zip(rewards, dones):
            episode_reward += r
            if d:
                episode_rewards.append(episode_reward)
                episode_reward = 0
        
        avg_reward = np.mean(episode_rewards) if episode_rewards else 0
        reward_history.append(avg_reward)
        kl_history.append(final_kl)
        loss_history.append(value_loss)
        
        elapsed_time = time.time() - start_time
        print(f"{iteration + 1:<10} {avg_reward:<12.2f} {final_kl:<12.6f} {value_loss:<12.6f} {elapsed_time:<10.1f}")
        
        if avg_reward >= 495:
            print(f"\n环境已解决！平均奖励达到 {avg_reward:.2f}")
            break
    
    env.close()
    
    return {
        'policy': policy,
        'value_net': value_net,
        'reward_history': reward_history,
        'kl_history': kl_history,
        'loss_history': loss_history,
        'total_time': time.time() - start_time
    }


def test_policy(policy, env_name='CartPole-v1', num_episodes=10):
    """
    测试训练好的策略
    """
    env = gym.make(env_name)
    rewards = []
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
                probs = policy(state_tensor)
                action = torch.argmax(probs, dim=1).item()
            
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward
        
        rewards.append(episode_reward)
        print(f"Test Episode {episode + 1}: Reward = {episode_reward}")
    
    env.close()
    return np.mean(rewards), rewards


def generate_report(results, test_mean, test_rewards, total_time):
    """
    生成执行报告
    """
    print("\n" + "=" * 70)
    print("TRPO 训练与评测报告")
    print("=" * 70)
    
    print("\n[训练配置]")
    print(f"  环境: CartPole-v1")
    print(f"  设备: CPU")
    print(f"  最大迭代次数: 100")
    print(f"  每次迭代步数: 2048")
    print(f"  折扣因子 (gamma): 0.99")
    print(f"  GAE lambda: 0.95")
    print(f"  最大KL散度: 0.01")
    
    print("\n[训练结果]")
    print(f"  总训练时间: {total_time:.2f} 秒")
    print(f"  总迭代次数: {len(results['reward_history'])}")
    print(f"  最终平均奖励: {results['reward_history'][-1]:.2f}")
    print(f"  最高平均奖励: {max(results['reward_history']):.2f}")
    print(f"  最终KL散度: {results['kl_history'][-1]:.6f}")
    print(f"  最终价值损失: {results['loss_history'][-1]:.6f}")
    
    print("\n[测试结果]")
    print(f"  测试回合数: 10")
    print(f"  平均测试奖励: {test_mean:.2f}")
    print(f"  最高测试奖励: {max(test_rewards)}")
    print(f"  最低测试奖励: {min(test_rewards)}")
    print(f"  标准差: {np.std(test_rewards):.2f}")
    
    print("\n[收敛分析]")
    if test_mean >= 495:
        print("  ✓ 算法成功收敛！平均测试奖励超过 495")
    else:
        print(f"  △ 算法部分收敛，平均测试奖励: {test_mean:.2f}")
    
    if total_time < 1200:
        print(f"  ✓ 训练在 20 分钟内完成 ({total_time/60:.2f} 分钟)")
    else:
        print(f"  △ 训练超过 20 分钟 ({total_time/60:.2f} 分钟)")
    
    print("\n[核心组件实现状态]")
    print("  ✓ 策略网络 (Policy Network)")
    print("  ✓ 价值网络 (Value Network)")
    print("  ✓ KL散度计算")
    print("  ✓ 共轭梯度法 (Conjugate Gradient)")
    print("  ✓ 线性搜索 (Line Search)")
    print("  ✓ GAE优势估计")
    print("  ✓ 数据收集与预处理")
    
    print("\n" + "=" * 70)


def main():
    """主函数：执行完整的训练和测试流程"""
    print("\n开始 TRPO 训练...\n")
    
    results = train_trpo(
        env_name='CartPole-v1',
        max_iterations=100,
        num_steps=2048,
        gamma=0.99,
        lam=0.95,
        max_kl=0.01,
        damping=0.1,
        value_lr=0.01,
        hidden_dim=64,
        cg_iters=10
    )
    
    print("\n开始测试训练好的策略...\n")
    print("=" * 70)
    print("测试阶段 (10 回合)")
    print("=" * 70)
    
    test_mean, test_rewards = test_policy(results['policy'], 'CartPole-v1', num_episodes=10)
    
    generate_report(results, test_mean, test_rewards, results['total_time'])


if __name__ == "__main__":
    main()
