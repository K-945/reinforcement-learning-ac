"""
GRPO (Group Relative Policy Optimization) 完整实现
数字序列逻辑推理任务
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import random
import math
from typing import List, Tuple
import matplotlib.pyplot as plt

# ==================== 配置参数 ====================
class Config:
    # 任务配置
    vocab_size = 20  # 数字0-9 + 特殊符号
    seq_length = 10  # 序列长度
    num_samples = 3000  # 训练样本数
    batch_size = 32
    
    # 模型配置
    embed_dim = 128
    num_heads = 2
    num_layers = 2
    hidden_dim = 256
    dropout = 0.1
    
    # GRPO配置
    group_size = 8  # 每个prompt生成G个候选
    kl_coeff = 0.05  # KL惩罚系数
    eps_clip = 0.2  # PPO裁剪系数
    
    # 训练配置
    epochs = 30
    lr = 3e-4
    device = torch.device("cpu")  # 仅限CPU运行

# ==================== 数据集：数字序列推理 ====================
class SequenceDataset(Dataset):
    """
    数字序列推理任务：
    输入：包含递增模式的序列 [1,3,5,7,9,2,4,6,8,10]
    任务：模型需要识别模式并正确补全后续数字
    """
    def __init__(self, num_samples: int, seq_length: int):
        self.samples = []
        self._generate_data(num_samples, seq_length)
    
    def _generate_data(self, num_samples: int, seq_length: int):
        """生成模拟数据：包含各种数字模式的序列"""
        for _ in range(num_samples):
            # 随机选择一种模式
            pattern_type = random.choice(['add', 'multiply', 'alternate'])
            start = random.randint(1, 5)
            
            if pattern_type == 'add':
                # 等差数列模式
                step = random.randint(1, 3)
                seq = [start + i * step for i in range(seq_length)]
            elif pattern_type == 'multiply':
                # 等比数列模式
                factor = random.randint(2, 3)
                seq = [start * (factor ** i) for i in range(seq_length)]
            else:
                # 交替模式
                seq = []
                for i in range(seq_length):
                    if i % 2 == 0:
                        seq.append(start + i // 2)
                    else:
                        seq.append(start + i // 2 + 5)
            
            # 确保数字在vocab范围内
            seq = [min(max(1, x % 18 + 1), 18) for x in seq]
            self.samples.append(torch.tensor(seq, dtype=torch.long))
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.samples[idx]

# ==================== 轻量级Transformer模型 ====================
class TransformerBlock(nn.Module):
    """带残差连接的Transformer Block"""
    def __init__(self, embed_dim: int, num_heads: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim)
        )
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        # 自注意力
        attn_out, _ = self.attention(x, x, x, key_padding_mask=mask)
        x = self.norm1(x + self.dropout(attn_out))
        
        # 前馈网络
        ff_out = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_out))
        return x

class PolicyModel(nn.Module):
    """策略模型：词嵌入 + Transformer"""
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        
        # 词嵌入
        self.embedding = nn.Embedding(config.vocab_size, config.embed_dim)
        self.pos_embedding = nn.Parameter(torch.randn(1, config.seq_length, config.embed_dim))
        
        # Transformer层
        self.layers = nn.ModuleList([
            TransformerBlock(config.embed_dim, config.num_heads, config.hidden_dim, config.dropout)
            for _ in range(config.num_layers)
        ])
        
        # 输出层
        self.fc = nn.Linear(config.embed_dim, config.vocab_size)
        self.dropout = nn.Dropout(config.dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [batch_size, seq_length]
        return: [batch_size, seq_length, vocab_size]
        """
        batch_size, seq_len = x.shape
        
        # 嵌入
        x = self.embedding(x) + self.pos_embedding[:, :seq_len, :]
        x = self.dropout(x)
        
        # Transformer层
        for layer in self.layers:
            x = layer(x)
        
        # 输出logits
        logits = self.fc(x)
        return logits
    
    def get_log_probs(self, x: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """计算动作的对数概率"""
        logits = self.forward(x)  # [B, T, V]
        log_probs = torch.log_softmax(logits, dim=-1)  # [B, T, V]
        
        # 收集每个位置动作的对数概率
        action_log_probs = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)  # [B, T]
        return action_log_probs

# ==================== GRPO Trainer ====================
class GRPOTrainer:
    """Group Relative Policy Optimization 训练器"""
    def __init__(self, config: Config, model: PolicyModel):
        self.config = config
        self.model = model.to(config.device)
        
        # 创建参考模型（Old Policy）
        self.old_model = PolicyModel(config).to(config.device)
        self.old_model.load_state_dict(model.state_dict())
        self.old_model.eval()
        
        self.optimizer = optim.AdamW(self.model.parameters(), lr=config.lr)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=config.epochs)
        
        # 记录训练指标
        self.metrics = {
            'losses': [],
            'rewards': [],
            'kl_divs': [],
            'avg_rewards': []
        }
    
    def _update_old_model(self):
        """更新参考模型"""
        self.old_model.load_state_dict(self.model.state_dict())
    
    def _calculate_reward(self, sequences: torch.Tensor) -> torch.Tensor:
        """
        奖励函数：评估序列的"逻辑性"
        基于数字模式的一致性评分
        """
        batch_size, seq_len = sequences.shape
        rewards = torch.zeros(batch_size, device=self.config.device)
        
        for i in range(batch_size):
            seq = sequences[i].tolist()
            score = 0.0
            
            # 检查递增模式
            diffs = [seq[j+1] - seq[j] for j in range(seq_len-1)]
            if len(set(diffs)) <= 2:  # 步长变化较少
                score += 0.5
            
            # 检查是否有明显的数学规律
            # 检查等差
            if len(set(diffs)) == 1:
                score += 0.3
            
            # 检查奇偶模式
            odd_even_pattern = [x % 2 for x in seq]
            if len(set(odd_even_pattern[:3])) == 1:
                score += 0.2
            
            rewards[i] = score
        
        return rewards
    
    def _group_sample(self, prompts: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Group Sampling：对每个prompt生成G个候选回答
        返回：(prompts_expanded, sequences, log_probs, old_log_probs)
        """
        batch_size = prompts.shape[0]
        G = self.config.group_size
        
        # 扩展prompt到batch_size * G
        prompts_expanded = prompts.repeat_interleave(G, dim=0)  # [B*G, T]
        
        # 当前模型生成
        with torch.no_grad():
            logits = self.model(prompts_expanded)  # [B*G, T, V]
            probs = torch.softmax(logits, dim=-1)
            actions = torch.multinomial(probs.view(-1, self.config.vocab_size), 1)
            actions = actions.view(batch_size * G, self.config.seq_length)
            
            # 计算对数概率
            log_probs = self.model.get_log_probs(prompts_expanded, actions)  # [B*G, T]
            
            # 参考模型的对数概率
            old_log_probs = self.old_model.get_log_probs(prompts_expanded, actions)  # [B*G, T]
        
        return prompts_expanded, actions, log_probs, old_log_probs
    
    def _relative_reward_calculation(self, rewards: torch.Tensor, group_size: int) -> torch.Tensor:
        """
        组内奖励归一化：Mean-Zero & Standard Deviation Scaling
        """
        B = rewards.shape[0] // group_size
        
        # 按组重塑
        grouped_rewards = rewards.view(B, group_size)  # [B, G]
        
        # 组内归一化
        mean = grouped_rewards.mean(dim=1, keepdim=True)  # [B, 1]
        std = grouped_rewards.std(dim=1, keepdim=True) + 1e-8  # [B, 1]
        
        normalized_rewards = (grouped_rewards - mean) / std  # [B, G]
        
        return normalized_rewards.view(-1)  # [B*G]
    
    def _compute_loss(self, prompts: torch.Tensor, actions: torch.Tensor, old_log_probs: torch.Tensor, 
                     advantages: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算Loss：PPO裁剪损失 + KL散度约束
        修复：reward是sequence-level，log_prob是token-level
        将序列级别的奖励广播到所有token位置
        """
        # 重新计算当前模型的log_probs（需要梯度）
        log_probs = self.model.get_log_probs(prompts, actions)  # [B*G, T]
        
        # 重要性采样比率
        ratio = torch.exp(log_probs - old_log_probs)  # [B*G, T]
        
        # PPO裁剪
        ratio_clipped = torch.clamp(ratio, 1 - self.config.eps_clip, 1 + self.config.eps_clip)
        
        # 修复：将序列级别的advantages扩展到每个token位置 [B*G] -> [B*G, T]
        # 每个token共享同一个序列级别的奖励信号
        advantages = advantages.unsqueeze(1).expand(-1, self.config.seq_length)  # [B*G, T]
        
        # 策略损失（每个token的损失取平均）
        policy_loss = -torch.min(ratio * advantages, ratio_clipped * advantages).mean()
        
        # KL散度约束
        kl_div = torch.mean(torch.exp(old_log_probs) * (old_log_probs - log_probs))
        
        # 总损失
        total_loss = policy_loss + self.config.kl_coeff * kl_div
        
        return total_loss, kl_div
    
    def train_epoch(self, dataloader: DataLoader, epoch: int) -> dict:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        total_reward = 0.0
        total_kl = 0.0
        num_batches = 0
        
        for batch in dataloader:
            prompts = batch.to(self.config.device)  # [B, T]
            
            # 1. Group Sampling
            prompts_expanded, actions, log_probs, old_log_probs = self._group_sample(prompts)
            
            # 2. 计算奖励
            rewards = self._calculate_reward(actions)  # [B*G]
            
            # 3. 相对奖励计算
            normalized_rewards = self._relative_reward_calculation(rewards, self.config.group_size)
            
            # 4. 计算Loss和KL散度
            loss, kl_div = self._compute_loss(prompts_expanded, actions, old_log_probs, normalized_rewards)
            
            # 5. 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            # 记录指标
            total_loss += loss.item()
            total_reward += rewards.mean().item()
            total_kl += kl_div.item()
            num_batches += 1
        
        # 更新参考模型
        self._update_old_model()
        self.scheduler.step()
        
        # 计算平均指标
        avg_loss = total_loss / num_batches
        avg_reward = total_reward / num_batches
        avg_kl = total_kl / num_batches
        
        # 保存指标
        self.metrics['losses'].append(avg_loss)
        self.metrics['rewards'].append(avg_reward)
        self.metrics['kl_divs'].append(avg_kl)
        
        return {
            'epoch': epoch,
            'loss': avg_loss,
            'reward': avg_reward,
            'kl_div': avg_kl
        }
    
    def evaluate(self, test_dataset: SequenceDataset, num_samples: int = 100) -> dict:
        """评估模型性能"""
        self.model.eval()
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
        
        total_reward = 0.0
        all_sequences = []
        all_rewards = []
        
        with torch.no_grad():
            for batch in test_loader:
                prompts = batch.to(self.config.device)
                
                # 生成候选
                _, actions, _, _ = self._group_sample(prompts)
                
                # 计算奖励
                rewards = self._calculate_reward(actions)
                
                total_reward += rewards.sum().item()
                all_rewards.extend(rewards.tolist())
                
                # 收集一些样本用于展示
                if len(all_sequences) < 20:
                    all_sequences.extend(actions[:5].tolist())
        
        avg_reward = total_reward / (len(test_dataset) * self.config.group_size)
        self.metrics['avg_rewards'].append(avg_reward)
        
        return {
            'avg_reward': avg_reward,
            'sample_sequences': all_sequences[:10],
            'reward_distribution': all_rewards[:50]
        }

# ==================== 主训练流程 ====================
def main():
    print("=" * 60)
    print("GRPO (Group Relative Policy Optimization) 实现")
    print("任务：数字序列逻辑推理")
    print("=" * 60)
    
    config = Config()
    print(f"\n配置信息:")
    print(f"- 样本数量: {config.num_samples}")
    print(f"- 序列长度: {config.seq_length}")
    print(f"- Group大小: {config.group_size}")
    print(f"- KL惩罚系数: {config.kl_coeff}")
    print(f"- 训练轮数: {config.epochs}")
    print(f"- 设备: {config.device}")
    
    # 1. 创建数据集
    print("\n[1/5] 创建数据集...")
    train_dataset = SequenceDataset(config.num_samples, config.seq_length)
    test_dataset = SequenceDataset(500, config.seq_length)  # 测试集
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.batch_size, 
        shuffle=True,
        drop_last=True
    )
    
    # 2. 初始化模型
    print("\n[2/5] 初始化模型...")
    model = PolicyModel(config)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params:,}")
    
    # 3. 创建训练器
    print("\n[3/5] 创建GRPO训练器...")
    trainer = GRPOTrainer(config, model)
    
    # 4. 训练循环
    print("\n[4/5] 开始训练...")
    print("-" * 60)
    print(f"{'Epoch':^6} | {'Loss':^12} | {'Avg Reward':^12} | {'KL Div':^12}")
    print("-" * 60)
    
    for epoch in range(1, config.epochs + 1):
        metrics = trainer.train_epoch(train_loader, epoch)
        
        print(f"{metrics['epoch']:^6} | {metrics['loss']:^12.4f} | "
              f"{metrics['reward']:^12.4f} | {metrics['kl_div']:^12.6f}")
        
        # 每5轮评估一次
        if epoch % 5 == 0:
            eval_metrics = trainer.evaluate(test_dataset)
            print(f"       | 测试集奖励: {eval_metrics['avg_reward']:.4f}")
    
    print("-" * 60)
    print("训练完成!")
    
    # 5. 最终评估
    print("\n[5/5] 最终评估...")
    final_eval = trainer.evaluate(test_dataset)
    print(f"\n最终平均奖励: {final_eval['avg_reward']:.4f}")
    
    # 展示生成的序列示例
    print("\n生成的序列示例:")
    for i, seq in enumerate(final_eval['sample_sequences'][:5]):
        print(f"  示例 {i+1}: {seq}")
    
    # 6. 绘制训练曲线
    print("\n绘制训练曲线...")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle('GRPO Training Metrics', fontsize=16)
    
    # Loss曲线
    axes[0, 0].plot(trainer.metrics['losses'])
    axes[0, 0].set_title('Training Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].grid(True)
    
    # Reward曲线
    axes[0, 1].plot(trainer.metrics['rewards'])
    axes[0, 1].set_title('Average Reward')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].grid(True)
    
    # KL散度曲线
    axes[1, 0].plot(trainer.metrics['kl_divs'])
    axes[1, 0].set_title('KL Divergence')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].grid(True)
    
    # 奖励分布直方图
    axes[1, 1].hist(final_eval['reward_distribution'], bins=20)
    axes[1, 1].set_title('Reward Distribution (Test Set)')
    axes[1, 1].set_xlabel('Reward')
    axes[1, 1].set_ylabel('Frequency')
    
    plt.tight_layout()
    plt.savefig('training_metrics.png')
    print("训练曲线已保存为: training_metrics.png")
    
    print("\n" + "=" * 60)
    print("执行报告")
    print("=" * 60)
    print(f"1. 任务类型: 数字序列逻辑推理")
    print(f"2. 训练样本数: {config.num_samples}")
    print(f"3. 模型参数量: {total_params:,}")
    print(f"4. 训练轮数: {config.epochs}")
    print(f"5. 最终平均奖励: {final_eval['avg_reward']:.4f}")
    print(f"6. 训练曲线已保存: training_metrics.png")
    print("=" * 60)

if __name__ == "__main__":
    main()
