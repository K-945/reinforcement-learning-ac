import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
import numpy as np
from torch.distributions import Categorical

# Set device to CPU as required
device = torch.device("cpu")

class PolicyNetwork(nn.Module):
    """Policy network that outputs action probabilities"""
    def __init__(self, state_dim, action_dim, hidden_dim=64):
        super(PolicyNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.softmax(self.fc3(x))
        return x

    def get_distribution(self, states):
        probs = self.forward(states)
        return Categorical(probs)

    def get_log_prob(self, states, actions):
        dist = self.get_distribution(states)
        return dist.log_prob(actions)


class ValueNetwork(nn.Module):
    """Value network that estimates state values"""
    def __init__(self, state_dim, hidden_dim=64):
        super(ValueNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def compute_gae(next_value, rewards, masks, values, gamma=0.99, tau=0.95):
    """Compute Generalized Advantage Estimation"""
    values = values + [next_value]
    gae = 0
    returns = []
    for step in reversed(range(len(rewards))):
        delta = rewards[step] + gamma * values[step + 1] * masks[step] - values[step]
        gae = delta + gamma * tau * masks[step] * gae
        returns.insert(0, gae + values[step])
    returns = torch.tensor(returns, dtype=torch.float32)
    return returns


def compute_kl_divergence(old_probs, new_probs):
    """Compute KL divergence between old and new policy distributions"""
    kl = old_probs * (torch.log(old_probs + 1e-10) - torch.log(new_probs + 1e-10))
    return kl.sum(dim=-1).mean()


def get_flat_params(model):
    """Get flattened parameters from a model"""
    params = []
    for param in model.parameters():
        params.append(param.view(-1))
    return torch.cat(params)


def set_flat_params(model, flat_params):
    """Set flattened parameters to a model"""
    offset = 0
    for param in model.parameters():
        param_size = param.numel()
        param.data.copy_(flat_params[offset:offset+param_size].view(param.size()))
        offset += param_size


def compute_fisher_vector_product(policy, old_probs, states, p, damping=0.1):
    """Compute Fisher vector product for conjugate gradient"""
    new_probs = policy(states)
    kl = compute_kl_divergence(old_probs, new_probs)
    
    policy_params = list(policy.parameters())
    grad_kl = torch.autograd.grad(kl, policy_params, create_graph=True)
    grad_kl_flat = torch.cat([g.view(-1) for g in grad_kl])
    
    dot_product = torch.dot(grad_kl_flat, p)
    
    grad_dot = torch.autograd.grad(dot_product, policy_params)
    grad_dot_flat = torch.cat([g.contiguous().view(-1) for g in grad_dot])
    
    return grad_dot_flat + damping * p


def conjugate_gradient(fvp, b, max_iter=10, tol=1e-10):
    """Conjugate gradient method to solve Hx = g"""
    x = torch.zeros_like(b)
    r = b.clone()
    p = r.clone()
    r_dot_r = torch.dot(r, r)
    
    for i in range(max_iter):
        Ap = fvp(p)
        alpha = r_dot_r / (torch.dot(p, Ap) + 1e-8)
        x += alpha * p
        r -= alpha * Ap
        new_r_dot_r = torch.dot(r, r)
        if new_r_dot_r < tol:
            break
        beta = new_r_dot_r / r_dot_r
        p = r + beta * p
        r_dot_r = new_r_dot_r
    
    return x


def line_search(policy, old_probs, states, actions, advantages, full_step, delta=0.01, max_backtracks=10, decay_rate=0.5):
    """Line search to ensure KL divergence constraint and improve objective"""
    old_params = get_flat_params(policy)
    
    old_log_probs = policy.get_log_prob(states, actions).detach()
    old_ratio = torch.exp(old_log_probs - old_log_probs)
    surrogate_old = (old_ratio * advantages).mean()
    
    for step in range(max_backtracks):
        alpha = decay_rate ** step
        new_params = old_params + alpha * full_step
        set_flat_params(policy, new_params)
        
        new_probs = policy(states)
        kl = compute_kl_divergence(old_probs, new_probs)
        new_log_probs = policy.get_log_prob(states, actions)
        ratio = torch.exp(new_log_probs - old_log_probs)
        surrogate_new = (ratio * advantages).mean()
        
        if kl <= delta and surrogate_new >= surrogate_old:
            return new_params, kl.item(), surrogate_new.item() - surrogate_old.item()
    
    set_flat_params(policy, old_params)
    return old_params, 0, 0


def collect_trajectories(env, policy, value_net, max_steps=1000):
    """Collect trajectories by running the policy in the environment"""
    states = []
    actions = []
    rewards = []
    masks = []
    values = []
    episode_rewards = []
    
    state, _ = env.reset()
    episode_reward = 0
    
    for _ in range(max_steps):
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
        dist = policy.get_distribution(state_tensor)
        action = dist.sample().item()
        value = value_net(state_tensor).item()
        
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        
        states.append(state)
        actions.append(action)
        rewards.append(reward)
        masks.append(1 - done)
        values.append(value)
        
        episode_reward += reward
        
        if done:
            episode_rewards.append(episode_reward)
            state, _ = env.reset()
            episode_reward = 0
        else:
            state = next_state
    
    next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0).to(device)
    next_value = value_net(next_state_tensor).item()
    
    return (
        np.array(states),
        np.array(actions),
        np.array(rewards),
        np.array(masks),
        np.array(values),
        next_value,
        np.mean(episode_rewards) if episode_rewards else 0
    )


def test_policy(env, policy, num_episodes=10):
    """Test the policy for a number of episodes"""
    rewards = []
    for _ in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0
        done = False
        while not done:
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
            dist = policy.get_distribution(state_tensor)
            action = dist.sample().item()
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward
        rewards.append(episode_reward)
    return np.mean(rewards)


def main():
    # Hyperparameters
    env_name = "CartPole-v1"
    max_iterations = 100
    max_steps_per_iteration = 2000
    gamma = 0.99
    tau = 0.95
    delta = 0.01  # KL divergence threshold
    value_epochs = 5
    batch_size = 64
    hidden_dim = 64
    value_lr = 3e-4

    # Create environment
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    # Initialize networks
    policy_net = PolicyNetwork(state_dim, action_dim, hidden_dim).to(device)
    value_net = ValueNetwork(state_dim, hidden_dim).to(device)
    value_optimizer = optim.Adam(value_net.parameters(), lr=value_lr)

    # Training loop
    print("Starting TRPO training...")
    print("=" * 60)
    print(f"{'Iteration':<10} {'Avg Reward':<12} {'KL Divergence':<15} {'Value Loss':<12}")
    print("=" * 60)

    final_avg_reward = 0
    for iteration in range(max_iterations):
        # Collect trajectories
        states, actions, rewards, masks, values, next_value, avg_reward = collect_trajectories(
            env, policy_net, value_net, max_steps=max_steps_per_iteration
        )
        final_avg_reward = avg_reward

        # Compute GAE
        returns = compute_gae(next_value, rewards, masks, values.tolist(), gamma, tau)

        # Convert to tensors
        states_tensor = torch.FloatTensor(states).to(device)
        actions_tensor = torch.LongTensor(actions).to(device)
        returns_tensor = returns.to(device)
        values_tensor = torch.FloatTensor(values).to(device)

        # Compute and standardize advantages
        advantages = returns_tensor - values_tensor
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Compute old probabilities
        old_probs = policy_net(states_tensor).detach()

        # Compute surrogate objective
        log_probs = policy_net.get_log_prob(states_tensor, actions_tensor)
        old_log_probs = log_probs.detach()
        ratio = torch.exp(log_probs - old_log_probs)
        surrogate_objective = (ratio * advantages).mean()

        # Compute KL divergence
        kl = compute_kl_divergence(old_probs, policy_net(states_tensor))

        # Compute policy gradient
        policy_params = list(policy_net.parameters())
        grad_surrogate = torch.autograd.grad(surrogate_objective, policy_params)
        grad_surrogate_flat = torch.cat([g.view(-1) for g in grad_surrogate])

        # Define Fisher vector product function
        def fvp(p):
            return compute_fisher_vector_product(policy_net, old_probs, states_tensor, p)

        # Conjugate gradient to find search direction
        full_step = conjugate_gradient(fvp, grad_surrogate_flat)

        # Compute step size scaling to satisfy KL constraint
        shs = 0.5 * torch.dot(full_step, fvp(full_step))
        alpha = torch.sqrt(2 * delta / (shs + 1e-8))
        full_step = alpha * full_step

        # Line search
        new_params, kl_value, improvement = line_search(
            policy_net, old_probs, states_tensor, actions_tensor, advantages, full_step, delta
        )

        # Update value network
        value_loss = 0
        for _ in range(value_epochs):
            indices = torch.randperm(len(states_tensor))
            shuffled_states = states_tensor[indices]
            shuffled_returns = returns_tensor[indices]

            for i in range(0, len(states_tensor), batch_size):
                batch_states = shuffled_states[i:i+batch_size]
                batch_returns = shuffled_returns[i:i+batch_size]

                value_pred = value_net(batch_states).squeeze()
                value_loss = nn.MSELoss()(value_pred, batch_returns)

                value_optimizer.zero_grad()
                value_loss.backward()
                value_optimizer.step()

        # Print progress
        print(f"{iteration+1:<10} {avg_reward:<12.2f} {kl_value:<15.4f} {value_loss.item():<12.4f}")

        # Early stopping if reward is high enough
        if avg_reward >= 475:
            print("=" * 60)
            print(f"Early stopping at iteration {iteration+1} with average reward {avg_reward:.2f}")
            break

    print("=" * 60)
    print("Training completed!")

    # Test the policy
    print("\nTesting policy...")
    test_avg_reward = test_policy(env, policy_net, num_episodes=10)
    print(f"Test Average Reward over 10 episodes: {test_avg_reward:.2f}")

    # Generate execution report
    print("\n" + "=" * 60)
    print("EXECUTION REPORT")
    print("=" * 60)
    print(f"Environment: {env_name}")
    print(f"Algorithm: TRPO")
    print(f"Training Iterations: {iteration+1}")
    print(f"Final Training Average Reward: {final_avg_reward:.2f}")
    print(f"Test Average Reward (10 episodes): {test_avg_reward:.2f}")
    print(f"Device: {device}")
    print("=" * 60)


if __name__ == "__main__":
    main()
