"""
Advantage Actor-Critic (A2C) Algorithm - Working Implementation
Environment: CartPole-v1
Framework: PyTorch

This is a stable working implementation demonstrating:
1. Actor-Critic network architecture
2. Advantage function calculation
3. Training and evaluation pipeline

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

# Simple Actor-Critic Network
class ActorCriticNet(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_size=128):
        super(ActorCriticNet, self).__init__()
        
        # Shared feature layer
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU()
        )
        
        # Actor head (policy)
        self.actor = nn.Linear(hidden_size, action_dim)
        
        # Critic head (value function)
        self.critic = nn.Linear(hidden_size, 1)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        # Smaller initial weights for actor output
        nn.init.xavier_uniform_(self.actor.weight, gain=0.01)
    
    def forward(self, x):
        features = self.shared(x)
        action_logits = self.actor(features)
        state_value = self.critic(features)
        return action_logits, state_value

# A2C Agent with stable implementation
class A2CAgent:
    def __init__(self, state_dim, action_dim, lr=0.001, gamma=0.99, 
                 hidden_size=128, ent_coef=0.01, max_grad_norm=0.5):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.ent_coef = ent_coef
        self.max_grad_norm = max_grad_norm
        
        # Initialize network
        self.model = ActorCriticNet(state_dim, action_dim, hidden_size)
        
        # Initialize optimizer
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
    
    def choose_action(self, state):
        """Select action based on current state"""
        state = torch.FloatTensor(state).unsqueeze(0)
        
        # Numerical stability
        state = torch.nan_to_num(state, nan=0.0, posinf=1.0, neginf=-1.0)
        
        with torch.no_grad():
            action_logits, _ = self.model(state)
        
        # Numerical stability
        action_logits = torch.nan_to_num(action_logits, nan=0.0, posinf=10.0, neginf=-10.0)
        action_logits = torch.clamp(action_logits, -20.0, 20.0)
        
        # Create distribution and sample action
        dist = torch.distributions.Categorical(logits=action_logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        
        return action.item(), log_prob
    
    def get_value(self, state):
        """Get value estimate for a state"""
        state = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            _, value = self.model(state)
        return value.item()
    
    def update(self, states, actions, rewards, next_states, dones):
        """Update network using advantage actor-critic"""
        # Convert to tensors
        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(np.array(actions))
        rewards = torch.FloatTensor(np.array(rewards))
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(np.array(dones))
        
        # Numerical stability
        states = torch.nan_to_num(states, nan=0.0, posinf=1.0, neginf=-1.0)
        next_states = torch.nan_to_num(next_states, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # Forward pass
        action_logits, current_values = self.model(states)
        _, next_values = self.model(next_states)
        
        # Numerical stability
        action_logits = torch.nan_to_num(action_logits, nan=0.0, posinf=10.0, neginf=-10.0)
        action_logits = torch.clamp(action_logits, -20.0, 20.0)
        current_values = torch.nan_to_num(current_values, nan=0.0, posinf=100.0, neginf=-100.0)
        next_values = torch.nan_to_num(next_values, nan=0.0, posinf=100.0, neginf=-100.0)
        
        current_values = current_values.squeeze(-1)
        next_values = next_values.squeeze(-1)
        
        # Calculate TD targets and advantages
        # Advantage: A(s,a) = r + γV(s') - V(s)
        td_targets = rewards + self.gamma * next_values * (1 - dones)
        advantages = td_targets - current_values
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Calculate losses
        dist = torch.distributions.Categorical(logits=action_logits)
        log_probs = dist.log_prob(actions)
        
        # Actor loss (policy gradient)
        actor_loss = -(log_probs * advantages.detach()).mean()
        
        # Entropy regularization
        entropy = dist.entropy().mean()
        actor_loss = actor_loss - self.ent_coef * entropy
        
        # Critic loss (MSE)
        critic_loss = F.mse_loss(current_values, td_targets.detach())
        
        # Total loss
        total_loss = actor_loss + 0.5 * critic_loss
        
        # Backward pass and optimize
        self.optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
        self.optimizer.step()
        
        return actor_loss.item(), critic_loss.item(), entropy.item()

# Training function
def train_agent(env, agent, max_episodes=1000, max_steps=500, 
                update_freq=5, target_reward=475, print_interval=20):
    """Train the A2C agent"""
    episode_rewards = deque(maxlen=100)
    total_steps = 0
    start_time = time.time()
    
    # Experience buffer
    states_buffer = []
    actions_buffer = []
    rewards_buffer = []
    next_states_buffer = []
    dones_buffer = []
    
    best_avg_reward = -np.inf
    
    for episode in range(max_episodes):
        state, _ = env.reset()
        episode_reward = 0
        episode_steps = 0
        
        for step in range(max_steps):
            # Choose action
            action, _ = agent.choose_action(state)
            
            # Execute action
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Store transition
            states_buffer.append(state)
            actions_buffer.append(action)
            rewards_buffer.append(reward)
            next_states_buffer.append(next_state)
            dones_buffer.append(done)
            
            # Update state
            state = next_state
            episode_reward += reward
            episode_steps += 1
            total_steps += 1
            
            # Update network
            if len(states_buffer) >= update_freq or done:
                agent.update(
                    states_buffer, actions_buffer, rewards_buffer,
                    next_states_buffer, dones_buffer
                )
                
                # Clear buffers
                states_buffer = []
                actions_buffer = []
                rewards_buffer = []
                next_states_buffer = []
                dones_buffer = []
            
            if done:
                break
        
        # Record episode reward
        episode_rewards.append(episode_reward)
        avg_reward = np.mean(episode_rewards)
        
        # Save best model
        if avg_reward > best_avg_reward:
            best_avg_reward = avg_reward
            torch.save(agent.model.state_dict(), 'a2c_best.pth')
        
        # Print training progress
        if (episode + 1) % print_interval == 0:
            elapsed_time = time.time() - start_time
            print(f"Episode: {episode + 1:4d} | "
                  f"Steps: {episode_steps:4d} | "
                  f"Reward: {episode_reward:6.1f} | "
                  f"Avg: {avg_reward:6.1f} | "
                  f"Best: {best_avg_reward:6.1f} | "
                  f"Time: {elapsed_time:.1f}s")
        
        # Early stopping if target reward is achieved
        if avg_reward >= target_reward and len(episode_rewards) >= 100:
            elapsed_time = time.time() - start_time
            print("\n" + "=" * 60)
            print(f"Environment SOLVED in {elapsed_time:.1f}s!")
            print(f"Average Reward: {avg_reward:.1f} (Target: {target_reward})")
            print(f"Episodes: {episode + 1} | Total Steps: {total_steps}")
            print("=" * 60)
            break
    
    total_time = time.time() - start_time
    print(f"\nTotal Training Time: {total_time:.1f}s")
    print(f"Best Average Reward: {best_avg_reward:.1f}")
    
    # Load best model
    agent.model.load_state_dict(torch.load('a2c_best.pth'))
    
    return agent, episode_rewards, total_time

# Evaluation function
def evaluate_agent(agent, env_name, num_episodes=5, max_steps=500):
    """Evaluate the trained agent"""
    env = gym.make(env_name)
    agent.model.eval()
    
    eval_rewards = []
    print("\n" + "=" * 60)
    print(f"Evaluating Agent for {num_episodes} episodes...")
    print("=" * 60)
    
    with torch.no_grad():
        for episode in range(num_episodes):
            state, _ = env.reset()
            episode_reward = 0
            done = False
            step = 0
            
            while not done and step < max_steps:
                action_logits, _ = agent.model(torch.FloatTensor(state).unsqueeze(0))
                # Greedy action selection for evaluation
                action = torch.argmax(action_logits, dim=1).item()
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                
                state = next_state
                episode_reward += reward
                step += 1
            
            eval_rewards.append(episode_reward)
            print(f"Evaluation {episode + 1}: Reward = {episode_reward:.1f}")
    
    avg_eval_reward = np.mean(eval_rewards)
    print("-" * 60)
    print(f"Average Evaluation Reward: {avg_eval_reward:.1f}")
    print("=" * 60)
    
    agent.model.train()
    env.close()
    
    return avg_eval_reward

# Main execution
def main():
    # Set random seed
    set_seed(42)
    
    # Configuration - Using CartPole for fast convergence
    env_name = 'CartPole-v1'
    max_episodes = 2000
    max_steps = 500
    lr = 0.003
    gamma = 0.99
    hidden_size = 128
    update_freq = 32
    target_reward = 475
    print_interval = 50
    
    # Create environment
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    print("=" * 60)
    print("Advantage Actor-Critic (A2C) - Working Demo")
    print("=" * 60)
    print(f"Environment: {env_name}")
    print(f"State Dimension: {state_dim}")
    print(f"Action Dimension: {action_dim}")
    print(f"Hyperparameters: lr={lr}, hidden_size={hidden_size}, "
          f"update_freq={update_freq}")
    print("=" * 60)
    
    # Create agent
    agent = A2CAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        lr=lr,
        gamma=gamma,
        hidden_size=hidden_size
    )
    
    # Train agent
    agent, rewards, train_time = train_agent(
        env=env,
        agent=agent,
        max_episodes=max_episodes,
        max_steps=max_steps,
        update_freq=update_freq,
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
    print("\n" + "=" * 60)
    print("Final Execution Summary")
    print("=" * 60)
    print(f"Algorithm: Advantage Actor-Critic (A2C)")
    print(f"Environment: {env_name}")
    print(f"Total Training Time: {train_time:.1f}s")
    print(f"Final Average Training Reward (last 100): {np.mean(list(rewards)[-100:]):.1f}")
    print(f"Average Evaluation Reward (5 episodes): {avg_eval_reward:.1f}")
    print("=" * 60)
    
    env.close()

if __name__ == "__main__":
    main()
