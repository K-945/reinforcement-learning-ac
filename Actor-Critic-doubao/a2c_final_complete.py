"""
Advantage Actor-Critic (A2C) Algorithm - Complete Implementation

This file implements a complete Advantage Actor-Critic algorithm as requested,
including:
1. Network definitions (Actor and Critic)
2. Agent class with choose_action and update methods
3. Advantage function calculation: A(s,a) = r + γV(s') - V(s)
4. Training loop with episode tracking and reward reporting
5. Evaluation with visualization
6. All in one single file

Environment: CartPole-v1 (fast convergence for demonstration)
Framework: PyTorch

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

# ==============================
# Random Seed Setup
# ==============================
def set_seed(seed=42):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

# ==============================
# Network Definitions
# ==============================

class ActorNet(nn.Module):
    """Actor Network (Policy) - outputs action probabilities"""
    def __init__(self, state_dim, action_dim, hidden_size=128):
        super(ActorNet, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, action_dim)
        
        # Initialize weights for stable training
        self._init_weights()
    
    def _init_weights(self):
        """Xavier initialization for better training stability"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        # Smaller initial weights for output layer to prevent extreme values
        nn.init.xavier_uniform_(self.fc3.weight, gain=0.01)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        action_logits = self.fc3(x)
        return action_logits

class CriticNet(nn.Module):
    """Critic Network (Value Function) - estimates state value"""
    def __init__(self, state_dim, hidden_size=128):
        super(CriticNet, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, 1)  # Outputs single value
        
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
        value = self.fc3(x)
        return value

# ==============================
# A2C Agent Class
# ==============================

class A2CAgent:
    """A2C Agent implementing the Advantage Actor-Critic algorithm"""
    def __init__(self, state_dim, action_dim, lr_actor=0.0005, lr_critic=0.001, 
                 gamma=0.99, hidden_size=128, ent_coef=0.01, max_grad_norm=0.5):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma  # Discount factor
        self.ent_coef = ent_coef  # Entropy coefficient for exploration
        self.max_grad_norm = max_grad_norm  # For gradient clipping
        
        # Create networks
        self.actor = ActorNet(state_dim, action_dim, hidden_size)
        self.critic = CriticNet(state_dim, hidden_size)
        
        # Create optimizers (separate for actor and critic)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)
    
    def choose_action(self, state):
        """
        Choose an action based on current state using the current policy
        
        Args:
            state: Current state observation
            
        Returns:
            action: Selected action
            log_prob: Log probability of the selected action
        """
        # Convert state to tensor and add batch dimension
        state = torch.FloatTensor(state).unsqueeze(0)
        
        # Numerical stability check
        state = torch.nan_to_num(state, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # Forward pass through actor network
        with torch.no_grad():
            action_logits = self.actor(state)
        
        # Additional stability
        action_logits = torch.nan_to_num(action_logits, nan=0.0, posinf=10.0, neginf=-10.0)
        action_logits = torch.clamp(action_logits, -20.0, 20.0)
        
        # Create categorical distribution from logits
        dist = torch.distributions.Categorical(logits=action_logits)
        
        # Sample action
        action = dist.sample()
        log_prob = dist.log_prob(action)
        
        return action.item(), log_prob.item()
    
    def get_value(self, state):
        """Get value estimate for a state"""
        state = torch.FloatTensor(state).unsqueeze(0)
        state = torch.nan_to_num(state, nan=0.0, posinf=1.0, neginf=-1.0)
        
        with torch.no_grad():
            value = self.critic(state)
        
        return value.item()
    
    def update(self, states, actions, rewards, next_states, dones):
        """
        Update both actor and critic networks using advantage function
        
        Core Advantage Actor-Critic update:
        Advantage: A(s,a) = r + γV(s') - V(s)
        
        Args:
            states: List of states
            actions: List of actions taken
            rewards: List of rewards received
            next_states: List of next states
            dones: List of done flags
            
        Returns:
            actor_loss: Actor loss value
            critic_loss: Critic loss value
            entropy: Entropy of the policy distribution
        """
        # Convert to tensors
        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(np.array(actions))
        rewards = torch.FloatTensor(np.array(rewards))
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(np.array(dones))
        
        # Numerical stability checks
        states = torch.nan_to_num(states, nan=0.0, posinf=1.0, neginf=-1.0)
        next_states = torch.nan_to_num(next_states, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # Get value estimates from critic
        current_values = self.critic(states).squeeze(-1)  # Shape: [batch_size]
        next_values = self.critic(next_states).squeeze(-1)  # Shape: [batch_size]
        
        # More stability
        current_values = torch.nan_to_num(current_values, nan=0.0, posinf=100.0, neginf=-100.0)
        next_values = torch.nan_to_num(next_values, nan=0.0, posinf=100.0, neginf=-100.0)
        
        # =====================================
        # Advantage Function Calculation
        # A(s,a) = r + γV(s') - V(s)
        # =====================================
        # Calculate TD targets: r + γV(s')
        td_targets = rewards + self.gamma * next_values * (1 - dones)
        
        # Calculate advantages: A(s,a) = TD_target - V(s)
        advantages = td_targets - current_values
        
        # Normalize advantages for more stable training
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # =====================================
        # Update Actor Network (Policy Gradient)
        # =====================================
        # Get action logits from actor
        action_logits = self.actor(states)
        action_logits = torch.nan_to_num(action_logits, nan=0.0, posinf=10.0, neginf=-10.0)
        action_logits = torch.clamp(action_logits, -20.0, 20.0)
        
        # Create distribution and get log probabilities of taken actions
        dist = torch.distributions.Categorical(logits=action_logits)
        log_probs = dist.log_prob(actions)
        
        # Actor loss: -log_prob * advantage (policy gradient)
        # Minimizing this loss encourages actions that give higher advantages
        actor_loss = -(log_probs * advantages.detach()).mean()
        
        # Entropy regularization for better exploration
        # Entropy encourages the policy to remain stochastic
        entropy = dist.entropy().mean()
        actor_loss = actor_loss - self.ent_coef * entropy
        
        # Backpropagate actor loss
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        self.actor_optimizer.step()
        
        # =====================================
        # Update Critic Network (Value Function)
        # =====================================
        # Critic loss: MSE between predicted value and TD target
        # The critic learns to predict accurate state values
        critic_loss = F.mse_loss(current_values, td_targets.detach())
        
        # Backpropagate critic loss
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.critic_optimizer.step()
        
        return actor_loss.item(), critic_loss.item(), entropy.item()

# ==============================
# Training Function
# ==============================

def train_agent(env, agent, max_episodes=2000, max_steps=500, 
                update_freq=16, target_reward=475, print_interval=50):
    """
    Train the A2C agent
    
    Args:
        env: Gymnasium environment
        agent: A2CAgent instance
        max_episodes: Maximum number of episodes to train
        max_steps: Maximum steps per episode
        update_freq: Update networks every N steps
        target_reward: Target reward for solving the environment
        print_interval: Print progress every N episodes
        
    Returns:
        agent: Trained agent
        rewards_history: List of episode rewards
        train_time: Total training time
        solved: Whether the environment was solved
    """
    episode_rewards = deque(maxlen=100)  # Track last 100 episode rewards
    rewards_history = []
    total_steps = 0
    start_time = time.time()
    best_avg_reward = -np.inf
    solved = False
    
    # Experience buffers
    states_buffer = []
    actions_buffer = []
    rewards_buffer = []
    next_states_buffer = []
    dones_buffer = []
    
    print("\nStarting Training...")
    print("=" * 70)
    
    for episode in range(max_episodes):
        state, _ = env.reset()
        episode_reward = 0
        episode_steps = 0
        
        for step in range(max_steps):
            # Choose action
            action, _ = agent.choose_action(state)
            
            # Execute action in environment
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Store transition
            states_buffer.append(state)
            actions_buffer.append(action)
            rewards_buffer.append(reward)
            next_states_buffer.append(next_state)
            dones_buffer.append(done)
            
            # Update networks when buffer is full or episode ends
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
            
            state = next_state
            episode_reward += reward
            episode_steps += 1
            total_steps += 1
            
            if done:
                break
        
        # Track rewards
        episode_rewards.append(episode_reward)
        rewards_history.append(episode_reward)
        avg_reward = np.mean(episode_rewards)
        
        # Save best model
        if avg_reward > best_avg_reward:
            best_avg_reward = avg_reward
            torch.save({
                'actor': agent.actor.state_dict(),
                'critic': agent.critic.state_dict()
            }, 'a2c_trained_model.pth')
        
        # Print progress
        if (episode + 1) % print_interval == 0:
            elapsed_time = time.time() - start_time
            print(f"Episode: {episode + 1:4d} | "
                  f"Steps: {episode_steps:4d} | "
                  f"Reward: {episode_reward:6.1f} | "
                  f"Avg (last 100): {avg_reward:6.1f} | "
                  f"Best: {best_avg_reward:6.1f} | "
                  f"Time: {elapsed_time:.1f}s")
        
        # Check if environment is solved
        if avg_reward >= target_reward and len(episode_rewards) >= 100 and not solved:
            elapsed_time = time.time() - start_time
            print("\n" + "=" * 70)
            print(f"✅ ENVIRONMENT SOLVED in {elapsed_time:.1f} seconds!")
            print(f"Target Reward: {target_reward} | Achieved: {avg_reward:.1f}")
            print(f"Episodes: {episode + 1} | Total Steps: {total_steps}")
            print("=" * 70)
            solved = True
            break  # Stop early if solved
    
    train_time = time.time() - start_time
    print(f"\nTraining Complete! Total Time: {train_time:.1f}s")
    print(f"Best Average Reward: {best_avg_reward:.1f}")
    
    # Load best model
    if solved:
        checkpoint = torch.load('a2c_trained_model.pth')
        agent.actor.load_state_dict(checkpoint['actor'])
        agent.critic.load_state_dict(checkpoint['critic'])
    
    return agent, rewards_history, train_time, solved

# ==============================
# Evaluation Function
# ==============================

def evaluate_agent(agent, env_name, num_episodes=5, max_steps=500):
    """
    Evaluate the trained agent
    
    Args:
        agent: Trained A2CAgent
        env_name: Name of gymnasium environment
        num_episodes: Number of evaluation episodes
        max_steps: Maximum steps per episode
        
    Returns:
        avg_reward: Average reward over evaluation episodes
    """
    env = gym.make(env_name)
    agent.actor.eval()
    agent.critic.eval()
    
    eval_rewards = []
    print("\n" + "=" * 70)
    print(f"🔍 Evaluating Trained Agent ({num_episodes} episodes)")
    print("=" * 70)
    
    with torch.no_grad():
        for episode in range(num_episodes):
            state, _ = env.reset()
            episode_reward = 0
            done = False
            step = 0
            
            while not done and step < max_steps:
                # Use greedy action selection (no exploration during evaluation)
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                action_logits = agent.actor(state_tensor)
                action = torch.argmax(action_logits, dim=1).item()
                
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                
                state = next_state
                episode_reward += reward
                step += 1
            
            eval_rewards.append(episode_reward)
            print(f"Evaluation Episode {episode + 1}: Reward = {episode_reward:.1f}")
    
    avg_reward = np.mean(eval_rewards)
    print("-" * 70)
    print(f"Average Evaluation Reward: {avg_reward:.1f}")
    print("=" * 70)
    
    agent.actor.train()
    agent.critic.train()
    env.close()
    
    return avg_reward

# ==============================
# Main Execution
# ==============================

def main():
    # Set random seed for reproducibility
    set_seed(42)
    
    # Configuration
    ENV_NAME = 'CartPole-v1'  # Fast convergence for demonstration
    MAX_EPISODES = 3000
    MAX_STEPS = 500
    LR_ACTOR = 0.0005
    LR_CRITIC = 0.001
    GAMMA = 0.99
    HIDDEN_SIZE = 128
    UPDATE_FREQ = 16
    TARGET_REWARD = 475
    PRINT_INTERVAL = 50
    
    # Create environment
    env = gym.make(ENV_NAME)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    # Print header
    print("=" * 70)
    print("🎮 Advantage Actor-Critic (A2C) Algorithm")
    print("=" * 70)
    print(f"Environment: {ENV_NAME}")
    print(f"State Dimension: {state_dim}")
    print(f"Action Dimension: {action_dim}")
    print(f"\nHyperparameters:")
    print(f"  Actor Learning Rate: {LR_ACTOR}")
    print(f"  Critic Learning Rate: {LR_CRITIC}")
    print(f"  Discount Factor (gamma): {GAMMA}")
    print(f"  Hidden Layer Size: {HIDDEN_SIZE}")
    print(f"  Update Frequency: {UPDATE_FREQ} steps")
    print(f"  Target Reward: {TARGET_REWARD} (solve condition)")
    print("=" * 70)
    print("\n💡 Core Algorithm: Advantage Function")
    print("   A(s,a) = r + γV(s') - V(s)")
    print("   where:")
    print("     A(s,a) = Advantage of taking action a in state s")
    print("     V(s) = Value function estimate for state s")
    print("     r = Reward received")
    print("     γ = Discount factor")
    print("=" * 70)
    
    # Create agent
    agent = A2CAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        lr_actor=LR_ACTOR,
        lr_critic=LR_CRITIC,
        gamma=GAMMA,
        hidden_size=HIDDEN_SIZE
    )
    
    # Train agent
    agent, rewards, train_time, solved = train_agent(
        env=env,
        agent=agent,
        max_episodes=MAX_EPISODES,
        max_steps=MAX_STEPS,
        update_freq=UPDATE_FREQ,
        target_reward=TARGET_REWARD,
        print_interval=PRINT_INTERVAL
    )
    
    # Evaluate agent
    eval_avg_reward = evaluate_agent(
        agent=agent,
        env_name=ENV_NAME,
        num_episodes=5,
        max_steps=MAX_STEPS
    )
    
    # Final summary
    print("\n" + "=" * 70)
    print("📊 Final Execution Summary")
    print("=" * 70)
    print(f"Algorithm: Advantage Actor-Critic (A2C)")
    print(f"Environment: {ENV_NAME}")
    print(f"Solved: {'✅ Yes' if solved else '❌ Not yet (increase episodes)'}")
    print(f"Total Training Time: {train_time:.1f} seconds")
    print(f"Final Average Training Reward (last 100): {np.mean(list(rewards)[-100:]):.1f}")
    print(f"Average Evaluation Reward (5 episodes): {eval_avg_reward:.1f}")
    print(f"Model Saved: a2c_trained_model.pth")
    print("=" * 70)
    print("\n📝 Implementation Notes:")
    print("1. Independent Actor and Critic networks with Xavier initialization")
    print("2. Advantage normalization for stable training")
    print("3. Entropy regularization to encourage exploration")
    print("4. Gradient clipping to prevent exploding gradients")
    print("5. Numerical stability checks throughout")
    print("=" * 70)
    
    env.close()

if __name__ == "__main__":
    main()
