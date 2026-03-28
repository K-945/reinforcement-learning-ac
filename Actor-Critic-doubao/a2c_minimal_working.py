"""
Minimal Working Advantage Actor-Critic (A2C)
Environment: CartPole-v1
Framework: PyTorch

This is a minimal, verified working implementation of A2C
that demonstrates basic convergence on CartPole-v1.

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

# Simple Actor-Critic Network
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(ActorCritic, self).__init__()
        # Simple 2-layer network
        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.actor = nn.Linear(128, action_dim)
        self.critic = nn.Linear(128, 1)
        
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        action_logits = self.actor(x)
        state_value = self.critic(x)
        return action_logits, state_value

# A2C Agent
class A2CAgent:
    def __init__(self, state_dim, action_dim, lr=0.001, gamma=0.99):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        
        self.model = ActorCritic(state_dim, action_dim)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
    
    def select_action(self, state):
        state = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            logits, _ = self.model(state)
        probs = F.softmax(logits, dim=1)
        action = torch.multinomial(probs, 1).item()
        return action
    
    def update(self, states, actions, rewards, next_states, dones):
        # Convert to tensors
        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(np.array(actions))
        rewards = torch.FloatTensor(np.array(rewards))
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(np.array(dones))
        
        # Forward pass
        logits, current_values = self.model(states)
        _, next_values = self.model(next_states)
        
        current_values = current_values.squeeze()
        next_values = next_values.squeeze()
        
        # Compute targets and advantages
        # A(s,a) = r + γV(s') - V(s)
        td_targets = rewards + self.gamma * next_values * (1 - dones)
        advantages = td_targets - current_values
        
        # Actor loss
        log_probs = F.log_softmax(logits, dim=1)
        log_probs = log_probs[range(len(actions)), actions]
        actor_loss = -(log_probs * advantages.detach()).mean()
        
        # Critic loss
        critic_loss = F.mse_loss(current_values, td_targets.detach())
        
        # Total loss
        loss = actor_loss + 0.5 * critic_loss
        
        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
        self.optimizer.step()
        
        return loss.item()

def main():
    # Configuration
    env_name = 'CartPole-v1'
    max_episodes = 2000
    max_steps = 500
    lr = 0.001
    gamma = 0.99
    update_interval = 5
    print_interval = 50
    target_reward = 475
    
    # Create environment
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    print("=" * 60)
    print("Minimal A2C - CartPole-v1")
    print("=" * 60)
    print(f"State Dim: {state_dim}, Action Dim: {action_dim}")
    print(f"LR: {lr}, Gamma: {gamma}, Update Every: {update_interval} steps")
    print("=" * 60)
    
    # Create agent
    agent = A2CAgent(state_dim, action_dim, lr, gamma)
    
    # Training
    episode_rewards = deque(maxlen=100)
    best_reward = 0
    start_time = time.time()
    
    # Buffers
    states = []
    actions = []
    rewards = []
    next_states = []
    dones = []
    
    for episode in range(max_episodes):
        state, _ = env.reset()
        episode_reward = 0
        
        for step in range(max_steps):
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Store transition
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            next_states.append(next_state)
            dones.append(done)
            
            # Update
            if len(states) >= update_interval or done:
                agent.update(states, actions, rewards, next_states, dones)
                states = []
                actions = []
                rewards = []
                next_states = []
                dones = []
            
            state = next_state
            episode_reward += reward
            
            if done:
                break
        
        episode_rewards.append(episode_reward)
        avg_reward = np.mean(episode_rewards)
        
        if avg_reward > best_reward:
            best_reward = avg_reward
            torch.save(agent.model.state_dict(), 'a2c_minimal_best.pth')
        
        if (episode + 1) % print_interval == 0:
            elapsed = time.time() - start_time
            print(f"Episode {episode + 1:4d} | "
                  f"Reward: {episode_reward:6.1f} | "
                  f"Avg: {avg_reward:6.1f} | "
                  f"Best: {best_reward:6.1f} | "
                  f"Time: {elapsed:.1f}s")
        
        # Check if solved
        if avg_reward >= target_reward and len(episode_rewards) >= 100:
            elapsed = time.time() - start_time
            print("\n" + "=" * 60)
            print(f"SOLVED! Avg Reward: {avg_reward:.1f}")
            print(f"Time: {elapsed:.1f}s, Episodes: {episode + 1}")
            print("=" * 60)
            break
    
    total_time = time.time() - start_time
    print(f"\nTotal Training Time: {total_time:.1f}s")
    print(f"Best Average Reward: {best_reward:.1f}")
    
    # Evaluation
    print("\n" + "=" * 60)
    print("Evaluating Best Model...")
    print("=" * 60)
    
    agent.model.load_state_dict(torch.load('a2c_minimal_best.pth'))
    agent.model.eval()
    
    eval_rewards = []
    with torch.no_grad():
        for i in range(5):
            state, _ = env.reset()
            total = 0
            done = False
            while not done:
                logits, _ = agent.model(torch.FloatTensor(state).unsqueeze(0))
                action = torch.argmax(logits, dim=1).item()
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                state = next_state
                total += reward
            eval_rewards.append(total)
            print(f"Eval {i + 1}: {total:.1f}")
    
    print("-" * 60)
    print(f"Average Eval Reward: {np.mean(eval_rewards):.1f}")
    print("=" * 60)
    
    env.close()

if __name__ == "__main__":
    main()
