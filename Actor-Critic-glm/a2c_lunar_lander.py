"""
Advantage Actor-Critic (A2C) Algorithm Implementation
Environment: LunarLander-v3
Framework: PyTorch
Hardware: CPU only
Time Limit: < 20 minutes
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
import gymnasium as gym
import numpy as np
import time
from collections import deque


class ActorNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super(ActorNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.orthogonal_(self.fc1.weight, gain=np.sqrt(2))
        nn.init.orthogonal_(self.fc2.weight, gain=np.sqrt(2))
        nn.init.orthogonal_(self.fc3.weight, gain=0.01)
        nn.init.constant_(self.fc1.bias, 0)
        nn.init.constant_(self.fc2.bias, 0)
        nn.init.constant_(self.fc3.bias, 0)
        
    def forward(self, x):
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        logits = self.fc3(x)
        return logits


class CriticNetwork(nn.Module):
    def __init__(self, state_dim, hidden_dim=128):
        super(CriticNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.orthogonal_(self.fc1.weight, gain=np.sqrt(2))
        nn.init.orthogonal_(self.fc2.weight, gain=np.sqrt(2))
        nn.init.orthogonal_(self.fc3.weight, gain=1)
        nn.init.constant_(self.fc1.bias, 0)
        nn.init.constant_(self.fc2.bias, 0)
        nn.init.constant_(self.fc3.bias, 0)
        
    def forward(self, x):
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        value = self.fc3(x)
        return value


class A2CAgent:
    def __init__(self, state_dim, action_dim, hidden_dim=128, lr=3e-4, gamma=0.99, 
                 gae_lambda=0.95, entropy_coef=0.01, value_coef=0.5, max_grad_norm=0.5):
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.device = torch.device("cpu")
        
        self.actor = ActorNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.critic = CriticNetwork(state_dim, hidden_dim).to(self.device)
        
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr)
        
    def compute_gae(self, rewards, values, dones, next_value):
        advantages = []
        gae = 0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_val = next_value
            else:
                next_val = values[t + 1]
            
            delta = rewards[t] + self.gamma * next_val * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages.insert(0, gae)
        
        returns = [adv + val for adv, val in zip(advantages, values)]
        return advantages, returns
    
    def choose_action(self, state):
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            logits = self.actor(state)
            value = self.critic(state)
        
        probs = F.softmax(logits, dim=-1)
        probs = torch.clamp(probs, min=1e-10, max=1.0)
        
        dist = Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        
        return action.item(), log_prob, value.squeeze(), entropy
    
    def get_greedy_action(self, state):
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.actor(state)
            return torch.argmax(logits, dim=1).item()
    
    def update(self, states, actions, log_probs, values, rewards, dones, next_value):
        if len(rewards) == 0:
            return 0.0, 0.0
        
        advantages, returns = self.compute_gae(rewards, values, dones, next_value)
        
        advantages = torch.FloatTensor(advantages).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)
        
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        states_tensor = torch.FloatTensor(np.array(states)).to(self.device)
        actions_tensor = torch.LongTensor(actions).to(self.device)
        
        logits = self.actor(states_tensor)
        probs = F.softmax(logits, dim=-1)
        probs = torch.clamp(probs, min=1e-10, max=1.0)
        dist = Categorical(probs)
        new_log_probs = dist.log_prob(actions_tensor)
        entropy = dist.entropy()
        
        values_pred = self.critic(states_tensor).squeeze()
        
        policy_loss = -(new_log_probs * advantages.detach()).mean()
        value_loss = F.mse_loss(values_pred, returns)
        entropy_loss = -entropy.mean()
        
        self.actor_optimizer.zero_grad()
        actor_loss = policy_loss + self.entropy_coef * entropy_loss
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        self.actor_optimizer.step()
        
        self.critic_optimizer.zero_grad()
        critic_loss = self.value_coef * value_loss
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.critic_optimizer.step()
        
        return policy_loss.item(), value_loss.item()


def train():
    print("=" * 60)
    print("Advantage Actor-Critic (A2C) Training")
    print("=" * 60)
    
    env = gym.make('LunarLander-v3')
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    print(f"Environment: LunarLander-v3")
    print(f"State Dimension: {state_dim}")
    print(f"Action Dimension: {action_dim}")
    print(f"Device: CPU")
    print("=" * 60)
    
    agent = A2CAgent(
        state_dim, action_dim, 
        hidden_dim=128, 
        lr=3e-4, 
        gamma=0.99,
        gae_lambda=0.95,
        entropy_coef=0.01,
        value_coef=0.5,
        max_grad_norm=0.5
    )
    
    num_episodes = 1500
    max_steps = 1000
    update_freq = 10
    
    episode_rewards = []
    recent_rewards = deque(maxlen=50)
    total_steps = 0
    start_time = time.time()
    
    best_avg_reward = -float('inf')
    
    print("\nStarting Training...")
    print("-" * 60)
    
    for episode in range(1, num_episodes + 1):
        state, _ = env.reset()
        episode_reward = 0
        
        states = []
        actions = []
        log_probs = []
        values = []
        rewards = []
        dones = []
        
        for step in range(max_steps):
            action, log_prob, value, entropy = agent.choose_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            states.append(state)
            actions.append(action)
            log_probs.append(log_prob)
            values.append(value.item())
            rewards.append(reward)
            dones.append(float(done))
            
            episode_reward += reward
            total_steps += 1
            state = next_state
            
            if len(rewards) >= update_freq or done:
                with torch.no_grad():
                    next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0)
                    next_value = agent.critic(next_state_tensor).item()
                    if done:
                        next_value = 0
                
                agent.update(states, actions, log_probs, values, rewards, dones, next_value)
                
                states = []
                actions = []
                log_probs = []
                values = []
                rewards = []
                dones = []
            
            if done:
                break
        
        episode_rewards.append(episode_reward)
        recent_rewards.append(episode_reward)
        avg_reward = np.mean(recent_rewards)
        
        if avg_reward > best_avg_reward:
            best_avg_reward = avg_reward
        
        if episode % 50 == 0:
            elapsed_time = time.time() - start_time
            print(f"Episode {episode:4d} | "
                  f"Avg Reward (last 50): {avg_reward:8.2f} | "
                  f"Best Avg: {best_avg_reward:8.2f} | "
                  f"Steps: {total_steps:6d} | "
                  f"Time: {elapsed_time:.1f}s")
        
        if avg_reward >= 200 and len(recent_rewards) == 50:
            print(f"\nEnvironment solved in {episode} episodes!")
            print(f"Average reward: {avg_reward:.2f}")
            break
    
    training_time = time.time() - start_time
    env.close()
    
    print("-" * 60)
    print(f"Training Completed!")
    print(f"Total Episodes: {episode}")
    print(f"Total Steps: {total_steps}")
    print(f"Training Time: {training_time:.2f} seconds ({training_time/60:.2f} minutes)")
    print(f"Best Average Reward: {best_avg_reward:.2f}")
    print("=" * 60)
    
    return agent, episode_rewards, training_time


def evaluate(agent, num_episodes=5):
    print("\n" + "=" * 60)
    print("Evaluation Phase")
    print("=" * 60)
    
    env = gym.make('LunarLander-v3', render_mode=None)
    
    episode_rewards = []
    
    for episode in range(1, num_episodes + 1):
        state, _ = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            action = agent.get_greedy_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            episode_reward += reward
            state = next_state
        
        episode_rewards.append(episode_reward)
        print(f"Episode {episode}: Reward = {episode_reward:.2f}")
    
    env.close()
    
    avg_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    
    print("-" * 60)
    print(f"Average Reward: {avg_reward:.2f} +/- {std_reward:.2f}")
    print("=" * 60)
    
    return avg_reward, std_reward


def generate_report(training_time, episode_rewards, eval_avg, eval_std):
    print("\n" + "=" * 60)
    print("EXECUTION REPORT")
    print("=" * 60)
    
    final_avg = np.mean(episode_rewards[-50:]) if len(episode_rewards) >= 50 else np.mean(episode_rewards)
    
    print("\n[Configuration]")
    print(f"  Algorithm: Advantage Actor-Critic (A2C)")
    print(f"  Environment: LunarLander-v3")
    print(f"  Framework: PyTorch")
    print(f"  Device: CPU")
    
    print("\n[Network Architecture]")
    print(f"  Actor Network: MLP (State -> 128 -> 128 -> Actions)")
    print(f"  Critic Network: MLP (State -> 128 -> 128 -> Value)")
    print(f"  Activation: Tanh")
    print(f"  Learning Rate: 3e-4")
    print(f"  Discount Factor (gamma): 0.99")
    print(f"  GAE Lambda: 0.95")
    print(f"  Entropy Coefficient: 0.01")
    print(f"  Value Loss Coefficient: 0.5")
    
    print("\n[Training Results]")
    print(f"  Total Episodes: {len(episode_rewards)}")
    print(f"  Training Time: {training_time:.2f}s ({training_time/60:.2f} min)")
    print(f"  Final Average Reward (last 50 episodes): {final_avg:.2f}")
    print(f"  Best Reward Achieved: {max(episode_rewards):.2f}")
    
    print("\n[Evaluation Results]")
    print(f"  Test Episodes: 5")
    print(f"  Average Reward: {eval_avg:.2f} +/- {eval_std:.2f}")
    
    print("\n[Performance Assessment]")
    if eval_avg >= 200:
        status = "EXCELLENT - Environment Solved!"
    elif eval_avg >= 150:
        status = "GOOD - Near optimal performance"
    elif eval_avg >= 100:
        status = "MODERATE - Learning achieved"
    elif eval_avg >= 0:
        status = "BASIC - Some learning progress"
    else:
        status = "NEEDS IMPROVEMENT - Consider more training"
    print(f"  Status: {status}")
    
    print("\n[Time Constraint Check]")
    if training_time <= 1200:
        print(f"  PASSED - Training completed in {training_time/60:.2f} minutes (< 20 min)")
    else:
        print(f"  WARNING - Training took {training_time/60:.2f} minutes (> 20 min)")
    
    print("\n[Algorithm Details]")
    print(f"  Advantage Function: A(s,a) = Σ(γλ)^l * δ_l")
    print(f"  TD Error: δ = r + γV(s') - V(s)")
    print(f"  Actor Loss: -log(π(a|s)) * A(s,a) - 0.01 * H(π)")
    print(f"  Critic Loss: 0.5 * MSE(V(s), R)")
    
    print("=" * 60)


if __name__ == "__main__":
    agent, episode_rewards, training_time = train()
    
    eval_avg, eval_std = evaluate(agent, num_episodes=5)
    
    generate_report(training_time, episode_rewards, eval_avg, eval_std)
