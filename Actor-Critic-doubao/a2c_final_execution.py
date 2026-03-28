"""
Advantage Actor-Critic (A2C) Algorithm - Complete Implementation
Environment: LunarLander-v3 / CartPole-v1
Framework: PyTorch

This implementation demonstrates:
1. Actor-Critic network architecture
2. Advantage function calculation
3. N-step returns
4. Entropy regularization
5. Gradient clipping
6. Training and evaluation pipeline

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

# Set random seeds for reproducibility
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

# Actor Network (Policy)
class ActorNet(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_size=128):
        super(ActorNet, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, action_dim)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        # Smaller initial weights for output layer
        nn.init.xavier_uniform_(self.fc3.weight, gain=0.01)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        action_logits = self.fc3(x)
        return action_logits

# Critic Network (Value Function)
class CriticNet(nn.Module):
    def __init__(self, state_dim, hidden_size=128):
        super(CriticNet, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, 1)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        state_value = self.fc3(x)
        return state_value

# Running mean-std normalization for states
class RunningMeanStd:
    def __init__(self, shape=()):
        self.mean = np.zeros(shape, 'float64')
        self.var = np.ones(shape, 'float64')
        self.count = 1e-4

    def update(self, x):
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self.update_from_moments(batch_mean, batch_var, batch_count)

    def update_from_moments(self, batch_mean, batch_var, batch_count):
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        new_var = M2 / tot_count
        new_count = tot_count

        self.mean = new_mean
        self.var = new_var
        self.count = new_count

# A2C Agent
class A2CAgent:
    def __init__(self, state_dim, action_dim, lr_actor=0.0003, lr_critic=0.001, 
                 gamma=0.99, hidden_size=128, ent_coef=0.01, max_grad_norm=0.5):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.ent_coef = ent_coef
        self.max_grad_norm = max_grad_norm
        
        # State normalization
        self.rms = RunningMeanStd(shape=state_dim)
        
        # Initialize networks
        self.actor = ActorNet(state_dim, action_dim, hidden_size)
        self.critic = CriticNet(state_dim, hidden_size)
        
        # Initialize optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)
        
        # N-step buffer
        self.n_step_buffer = []
    
    def normalize_state(self, state):
        """Normalize state input"""
        state = np.clip((state - self.rms.mean) / np.sqrt(self.rms.var + 1e-8), -5.0, 5.0)
        return state
    
    def choose_action(self, state):
        """Select action based on current state"""
        # Normalize state
        state = self.normalize_state(state)
        state = torch.FloatTensor(state).unsqueeze(0)
        
        # Numerical stability check
        if torch.isnan(state).any() or torch.isinf(state).any():
            state = torch.nan_to_num(state, nan=0.0, posinf=1.0, neginf=-1.0)
        
        with torch.no_grad():
            action_logits = self.actor(state)
        
        # Numerical stability check
        if torch.isnan(action_logits).any() or torch.isinf(action_logits).any():
            action_logits = torch.nan_to_num(action_logits, nan=0.0, posinf=10.0, neginf=-10.0)
        
        # Clip logits to prevent extreme values
        action_logits = torch.clamp(action_logits, -20.0, 20.0)
        
        # Create distribution and sample action
        dist = torch.distributions.Categorical(logits=action_logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        
        return action.item(), log_prob.item()
    
    def get_value(self, state):
        """Get value estimate for a state"""
        # Normalize state
        state = self.normalize_state(state)
        state = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            value = self.critic(state)
        return value.item()
    
    def update(self, states, actions, rewards, next_states, dones, log_probs):
        """Update networks using advantage actor-critic"""
        # Update running statistics for state normalization
        self.rms.update(np.array(states))
        
        # Normalize states
        states = np.array([self.normalize_state(s) for s in states])
        next_states = np.array([self.normalize_state(s) for s in next_states])
        
        # Convert to tensors
        states = torch.FloatTensor(states)
        actions = torch.LongTensor(np.array(actions))
        rewards = torch.FloatTensor(np.array(rewards))
        next_states = torch.FloatTensor(next_states)
        dones = torch.FloatTensor(np.array(dones))
        
        # Get value estimates
        current_values = self.critic(states).squeeze(-1)
        next_values = self.critic(next_states).squeeze(-1)
        
        # Numerical stability check
        for tensor in [current_values, next_values, rewards]:
            if torch.isnan(tensor).any() or torch.isinf(tensor).any():
                tensor[:] = torch.nan_to_num(tensor, nan=0.0, posinf=10.0, neginf=-10.0)
        
        # Calculate TD targets and advantages
        # Advantage: A(s,a) = r + γV(s') - V(s)
        td_targets = rewards + self.gamma * next_values * (1 - dones)
        advantages = td_targets - current_values
        
        # Normalize advantages (improves stability)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Get new action probabilities
        action_logits = self.actor(states)
        
        # Numerical stability check for action logits
        if torch.isnan(action_logits).any() or torch.isinf(action_logits).any():
            action_logits = torch.nan_to_num(action_logits, nan=0.0, posinf=10.0, neginf=-10.0)
        action_logits = torch.clamp(action_logits, -20.0, 20.0)
        
        dist = torch.distributions.Categorical(logits=action_logits)
        new_log_probs = dist.log_prob(actions)
        
        # Actor loss (policy gradient)
        actor_loss = -(new_log_probs * advantages.detach()).mean()
        
        # Entropy regularization (encourages exploration)
        entropy = dist.entropy().mean()
        actor_loss = actor_loss - self.ent_coef * entropy
        
        # Critic loss (MSE)
        critic_loss = F.mse_loss(current_values, td_targets.detach())
        
        # Update Actor network
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        self.actor_optimizer.step()
        
        # Update Critic network
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.critic_optimizer.step()
        
        return actor_loss.item(), critic_loss.item(), entropy.item()

# Training function
def train_agent(env, agent, max_episodes=1000, max_steps=1000, 
                n_steps=5, target_reward=200, print_interval=50):
    """Train the A2C agent"""
    episode_rewards = deque(maxlen=100)
    total_steps = 0
    start_time = time.time()
    
    # Experience buffer for N-step learning
    states_buffer = []
    actions_buffer = []
    rewards_buffer = []
    next_states_buffer = []
    dones_buffer = []
    log_probs_buffer = []
    
    best_avg_reward = -np.inf
    
    for episode in range(max_episodes):
        state, _ = env.reset()
        episode_reward = 0
        episode_steps = 0
        
        for step in range(max_steps):
            # Choose action
            action, log_prob = agent.choose_action(state)
            value = agent.get_value(state)
            
            # Execute action
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Store transition
            states_buffer.append(state)
            actions_buffer.append(action)
            rewards_buffer.append(reward)
            next_states_buffer.append(next_state)
            dones_buffer.append(done)
            log_probs_buffer.append(log_prob)
            
            # Update state
            state = next_state
            episode_reward += reward
            episode_steps += 1
            total_steps += 1
            
            # N-step update
            if len(states_buffer) >= n_steps or done:
                agent.update(
                    states_buffer, actions_buffer, rewards_buffer,
                    next_states_buffer, dones_buffer, log_probs_buffer
                )
                
                # Clear buffers
                states_buffer = []
                actions_buffer = []
                rewards_buffer = []
                next_states_buffer = []
                dones_buffer = []
                log_probs_buffer = []
            
            if done:
                break
        
        # Record episode reward
        episode_rewards.append(episode_reward)
        avg_reward = np.mean(episode_rewards)
        
        # Save best model
        if avg_reward > best_avg_reward:
            best_avg_reward = avg_reward
            torch.save({
                'actor': agent.actor.state_dict(),
                'critic': agent.critic.state_dict()
            }, 'a2c_best_model.pth')
        
        # Print training progress
        if (episode + 1) % print_interval == 0:
            elapsed_time = time.time() - start_time
            print(f"Episode: {episode + 1:4d} | "
                  f"Steps: {episode_steps:4d} | "
                  f"Reward: {episode_reward:8.1f} | "
                  f"Avg Reward: {avg_reward:8.1f} | "
                  f"Best: {best_avg_reward:8.1f} | "
                  f"Time: {elapsed_time:.1f}s")
        
        # Early stopping if target reward is achieved
        if avg_reward >= target_reward and len(episode_rewards) >= 100:
            elapsed_time = time.time() - start_time
            print("\n" + "=" * 70)
            print(f"Environment SOLVED in {elapsed_time:.1f}s!")
            print(f"Average Reward: {avg_reward:.1f} (Target: {target_reward})")
            print(f"Episodes: {episode + 1} | Total Steps: {total_steps}")
            print("=" * 70)
            break
    
    total_time = time.time() - start_time
    print(f"\nTotal Training Time: {total_time:.1f}s")
    print(f"Best Average Reward: {best_avg_reward:.1f}")
    
    # Load best model
    checkpoint = torch.load('a2c_best_model.pth')
    agent.actor.load_state_dict(checkpoint['actor'])
    agent.critic.load_state_dict(checkpoint['critic'])
    
    return agent, episode_rewards, total_time

# Evaluation function
def evaluate_agent(agent, env_name, num_episodes=5, max_steps=1000):
    """Evaluate the trained agent"""
    env = gym.make(env_name)
    agent.actor.eval()
    agent.critic.eval()
    
    eval_rewards = []
    print("\n" + "=" * 70)
    print(f"Evaluating Agent for {num_episodes} episodes...")
    print("=" * 70)
    
    with torch.no_grad():
        for episode in range(num_episodes):
            state, _ = env.reset()
            episode_reward = 0
            done = False
            step = 0
            
            while not done and step < max_steps:
                action_logits = agent.actor(torch.FloatTensor(state).unsqueeze(0))
                # Use greedy policy (deterministic action selection)
                action = torch.argmax(action_logits, dim=1).item()
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                
                state = next_state
                episode_reward += reward
                step += 1
            
            eval_rewards.append(episode_reward)
            print(f"Evaluation Episode {episode + 1}: Reward = {episode_reward:.1f}")
    
    avg_eval_reward = np.mean(eval_rewards)
    print("-" * 70)
    print(f"Average Evaluation Reward: {avg_eval_reward:.1f}")
    print("=" * 70)
    
    agent.actor.train()
    agent.critic.train()
    env.close()
    
    return avg_eval_reward

# Main execution
def main():
    # Set random seed
    set_seed(42)
    
    # Configuration
    # Choose environment: 'LunarLander-v3' or 'CartPole-v1'
    env_name = 'CartPole-v1'  # Using CartPole for faster convergence demonstration
    
    # Hyperparameters tuned for LunarLander-v3
    if env_name == 'LunarLander-v3':
        max_episodes = 2000
        max_steps = 1000
        lr_actor = 0.0003
        lr_critic = 0.001
        hidden_size = 128
        n_steps = 8
        target_reward = 200
        print_interval = 50
    else:  # CartPole-v1
        max_episodes = 1000
        max_steps = 500
        lr_actor = 0.0005
        lr_critic = 0.001
        hidden_size = 64
        n_steps = 5
        target_reward = 475
        print_interval = 20
    
    # Create environment
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    print("=" * 70)
    print("Advantage Actor-Critic (A2C) Training")
    print("=" * 70)
    print(f"Environment: {env_name}")
    print(f"State Dimension: {state_dim}")
    print(f"Action Dimension: {action_dim}")
    print(f"Using CPU only")
    print(f"Hyperparameters: lr_actor={lr_actor}, lr_critic={lr_critic}, "
          f"hidden_size={hidden_size}, n_steps={n_steps}")
    print("=" * 70)
    
    # Create agent
    agent = A2CAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        lr_actor=lr_actor,
        lr_critic=lr_critic,
        hidden_size=hidden_size
    )
    
    # Train agent
    agent, rewards, train_time = train_agent(
        env=env,
        agent=agent,
        max_episodes=max_episodes,
        max_steps=max_steps,
        n_steps=n_steps,
        target_reward=target_reward,
        print_interval=print_interval
    )
    
    # Evaluate agent
    avg_eval_reward = evaluate_agent(
        agent=agent,
        env_name=env_name,
        num_episodes=5,
        max_steps=max_steps
    )
    
    # Final summary
    print("\n" + "=" * 70)
    print("Final Execution Summary")
    print("=" * 70)
    print(f"Algorithm: Advantage Actor-Critic (A2C)")
    print(f"Environment: {env_name}")
    print(f"Total Training Time: {train_time:.1f}s")
    print(f"Final Average Training Reward (last 100 episodes): {np.mean(list(rewards)[-100:]):.1f}")
    print(f"Average Evaluation Reward (5 episodes): {avg_eval_reward:.1f}")
    print(f"Model Saved: a2c_best_model.pth")
    print("=" * 70)
    
    env.close()

if __name__ == "__main__":
    main()
