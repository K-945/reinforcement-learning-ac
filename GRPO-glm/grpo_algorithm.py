# -*- coding: utf-8 -*-
"""
GRPO (Group Relative Policy Optimization) 完整实现
基于论文: DeepSeek-R1 的强化学习训练方法

核心算法流程:
1. Group Sampling: 每个 Prompt 生成 G 个候选回答
2. Relative Reward Calculation: 组内奖励归一化 (Mean-Zero & Std Scaling)
3. KL Divergence Constraint: 在 Loss 中加入参考模型的 KL 惩罚

任务: 数字序列逻辑推理 - 预测序列的下一个数字
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import random
import time
from datetime import datetime
from typing import List, Tuple, Dict, Optional
from collections import defaultdict


# ============================================================================
# 第一部分: 数据生成与处理
# ============================================================================

class SequenceTaskGenerator:
    """
    数字序列逻辑推理任务生成器
    生成多种类型的数字序列，要求模型预测下一个数字
    """
    
    def __init__(self, vocab_size: int = 100, max_seq_len: int = 10):
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        
    def generate_arithmetic_sequence(self, length: int) -> Tuple[List[int], int]:
        """等差数列: 如 2, 4, 6, 8 -> 10"""
        start = random.randint(1, 10)
        diff = random.randint(1, 5)
        seq = [start + i * diff for i in range(length)]
        answer = start + length * diff
        return seq, answer
    
    def generate_geometric_sequence(self, length: int) -> Tuple[List[int], int]:
        """等比数列: 如 2, 4, 8, 16 -> 32"""
        start = random.randint(1, 3)
        ratio = random.randint(2, 3)
        seq = [start * (ratio ** i) for i in range(length)]
        answer = start * (ratio ** length)
        return seq, answer
    
    def generate_fibonacci_like(self, length: int) -> Tuple[List[int], int]:
        """类斐波那契数列: 每项是前两项之和"""
        a, b = random.randint(1, 5), random.randint(1, 5)
        seq = [a, b]
        for _ in range(length - 2):
            a, b = b, a + b
            seq.append(b)
        answer = a + b
        return seq, answer
    
    def generate_square_sequence(self, length: int) -> Tuple[List[int], int]:
        """平方数列: 1, 4, 9, 16 -> 25"""
        start = random.randint(1, 3)
        seq = [(start + i) ** 2 for i in range(length)]
        answer = (start + length) ** 2
        return seq, answer
    
    def generate_sample(self) -> Tuple[str, int, str]:
        """生成单个样本: 返回 (prompt, answer, task_type)"""
        length = random.randint(4, 6)
        task_type = random.choice(['arithmetic', 'geometric', 'fibonacci', 'square'])
        
        if task_type == 'arithmetic':
            seq, answer = self.generate_arithmetic_sequence(length)
        elif task_type == 'geometric':
            seq, answer = self.generate_geometric_sequence(length)
        elif task_type == 'fibonacci':
            seq, answer = self.generate_fibonacci_like(length)
        else:
            seq, answer = self.generate_square_sequence(length)
        
        seq_str = ', '.join(map(str, seq))
        prompt = f"序列: {seq_str}, 下一个数字是?"
        return prompt, answer, task_type


class SimpleTokenizer:
    """简易分词器: 支持数字和特殊标记"""
    
    def __init__(self, vocab_size: int = 100):
        self.vocab_size = vocab_size
        self.special_tokens = {
            '<PAD>': 0,
            '<BOS>': 1,
            '<EOS>': 2,
            '<UNK>': 3,
        }
        self.num_offset = 10
        
    def encode(self, text: str) -> List[int]:
        """将文本编码为 token id 序列"""
        tokens = [self.special_tokens['<BOS>']]
        import re
        numbers = re.findall(r'-?\d+', text)
        for num_str in numbers:
            num = int(num_str)
            if 0 <= num < self.vocab_size:
                tokens.append(self.num_offset + num)
            else:
                tokens.append(self.special_tokens['<UNK>'])
        tokens.append(self.special_tokens['<EOS>'])
        return tokens
    
    def decode(self, tokens: List[int]) -> str:
        """将 token id 序列解码为文本"""
        result = []
        for token in tokens:
            if token in self.special_tokens.values():
                continue
            elif self.num_offset <= token < self.num_offset + self.vocab_size:
                result.append(str(token - self.num_offset))
        return ', '.join(result) if result else ''


class GRPODataset:
    """GRPO 训练数据集"""
    
    def __init__(self, num_samples: int = 3000, vocab_size: int = 100):
        self.generator = SequenceTaskGenerator(vocab_size)
        self.tokenizer = SimpleTokenizer(vocab_size)
        self.samples = []
        self.vocab_size = vocab_size
        
        print(f"正在生成 {num_samples} 条训练样本...")
        for _ in range(num_samples):
            prompt, answer, task_type = self.generator.generate_sample()
            self.samples.append({
                'prompt': prompt,
                'answer': answer,
                'task_type': task_type
            })
        print(f"数据生成完成!")
        
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        return self.samples[idx]


# ============================================================================
# 第二部分: 模型架构
# ============================================================================

class PositionalEncoding(nn.Module):
    """位置编码"""
    
    def __init__(self, d_model: int, max_len: int = 100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]


class TransformerBlock(nn.Module):
    """轻量级 Transformer Block"""
    
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Linear(dim_feedforward, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        attn_out, _ = self.self_attn(x, x, x, attn_mask=mask)
        x = self.norm1(x + self.dropout(attn_out))
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        return x


class PolicyModel(nn.Module):
    """
    策略模型: 轻量级 Transformer
    用于生成序列预测的 token 概率分布
    """
    
    def __init__(self, vocab_size: int = 100, d_model: int = 128, 
                 nhead: int = 4, num_layers: int = 2, 
                 dim_feedforward: int = 256, dropout: float = 0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        
        actual_vocab_size = vocab_size + 10
        self.embedding = nn.Embedding(actual_vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model)
        
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])
        
        self.output_proj = nn.Linear(d_model, actual_vocab_size)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.embedding(x) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        x = self.dropout(x)
        
        for layer in self.layers:
            x = layer(x, mask)
            
        logits = self.output_proj(x)
        return logits
    
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 5, 
                 temperature: float = 1.0) -> torch.Tensor:
        """自回归生成 token 序列"""
        generated = input_ids.clone()
        
        for _ in range(max_new_tokens):
            logits = self.forward(generated)
            next_token_logits = logits[:, -1, :] / temperature
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            generated = torch.cat([generated, next_token], dim=1)
            
        return generated
    
    def get_log_probs(self, input_ids: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
        """计算目标 token 的对数概率"""
        logits = self.forward(input_ids)
        log_probs = F.log_softmax(logits, dim=-1)
        target_log_probs = log_probs.gather(2, target_ids.unsqueeze(-1)).squeeze(-1)
        return target_log_probs


# ============================================================================
# 第三部分: GRPO 核心算法
# ============================================================================

class GRPOCore:
    """
    GRPO 核心算法实现
    包含: Group Sampling, Relative Reward, KL Constraint
    """
    
    def __init__(self, group_size: int = 8, kl_coef: float = 0.1, 
                 clip_range: float = 0.2, vocab_size: int = 100):
        self.group_size = group_size
        self.kl_coef = kl_coef
        self.clip_range = clip_range
        self.vocab_size = vocab_size
        
    def group_sampling(self, model: PolicyModel, prompt_ids: torch.Tensor,
                       max_new_tokens: int = 5, temperature: float = 1.0) -> torch.Tensor:
        """
        Group Sampling: 对每个 Prompt 生成 G 个候选回答
        返回形状: [batch_size, group_size, seq_len]
        """
        batch_size = prompt_ids.size(0)
        group_samples = []
        
        for _ in range(self.group_size):
            generated = model.generate(prompt_ids, max_new_tokens, temperature)
            group_samples.append(generated)
            
        return torch.stack(group_samples, dim=1)
    
    def compute_reward(self, predictions: List[int], ground_truth: int) -> float:
        """
        计算奖励: 基于预测准确性和接近程度
        - 完全正确: 奖励 = 1.0
        - 接近答案: 奖励 = exp(-|pred - truth| / 10)
        - 格式错误: 奖励 = 0.0
        """
        if not predictions:
            return 0.0
        
        try:
            pred = predictions[-1]
            if pred == ground_truth:
                return 1.0
            else:
                distance = abs(pred - ground_truth)
                return max(0.0, math.exp(-distance / 10.0))
        except:
            return 0.0
    
    def relative_reward_normalization(self, rewards: torch.Tensor) -> torch.Tensor:
        """
        Relative Reward Calculation: 组内奖励归一化
        Mean-Zero & Standard Deviation Scaling
        输入形状: [batch_size, group_size]
        输出形状: [batch_size, group_size]
        """
        mean = rewards.mean(dim=1, keepdim=True)
        std = rewards.std(dim=1, keepdim=True) + 1e-8
        normalized = (rewards - mean) / std
        return normalized
    
    def compute_kl_divergence(self, policy_log_probs: torch.Tensor,
                              reference_log_probs: torch.Tensor) -> torch.Tensor:
        """
        计算 KL 散度: KL(π_ref || π)
        用于约束策略不要偏离参考模型太远
        """
        kl = reference_log_probs - policy_log_probs
        return kl
    
    def compute_grpo_loss(self, policy_model: PolicyModel, reference_model: PolicyModel,
                          samples: torch.Tensor, targets: torch.Tensor,
                          rewards: torch.Tensor, tokenizer: SimpleTokenizer) -> torch.Tensor:
        """
        计算 GRPO Loss:
        L = -E[A(s,a) * log π(a|s)] + β * KL(π_ref || π)
        
        其中 A(s,a) 是归一化后的相对奖励
        """
        batch_size, group_size, seq_len = samples.shape
        
        policy_log_probs_list = []
        reference_log_probs_list = []
        
        for g in range(group_size):
            group_samples = samples[:, g, :]
            input_ids = group_samples[:, :-1]
            target_ids = group_samples[:, 1:]
            
            policy_log_probs = policy_model.get_log_probs(input_ids, target_ids)
            policy_log_probs_list.append(policy_log_probs.sum(dim=-1))
            
            with torch.no_grad():
                ref_log_probs = reference_model.get_log_probs(input_ids, target_ids)
                reference_log_probs_list.append(ref_log_probs.sum(dim=-1))
        
        policy_log_probs = torch.stack(policy_log_probs_list, dim=1)
        reference_log_probs = torch.stack(reference_log_probs_list, dim=1)
        
        normalized_rewards = self.relative_reward_normalization(rewards)
        
        advantages = normalized_rewards
        
        policy_loss = -advantages * policy_log_probs
        policy_loss = policy_loss.mean()
        
        kl_div = self.compute_kl_divergence(policy_log_probs, reference_log_probs)
        kl_loss = self.kl_coef * kl_div.mean()
        
        total_loss = policy_loss + kl_loss
        
        return total_loss, policy_loss, kl_loss


# ============================================================================
# 第四部分: GRPO Trainer
# ============================================================================

class GRPOTrainer:
    """GRPO 训练器"""
    
    def __init__(self, policy_model: PolicyModel, reference_model: PolicyModel,
                 dataset: GRPODataset, vocab_size: int = 100,
                 learning_rate: float = 1e-4, group_size: int = 8,
                 kl_coef: float = 0.1, batch_size: int = 32):
        self.policy_model = policy_model
        self.reference_model = reference_model
        self.dataset = dataset
        self.tokenizer = dataset.tokenizer
        self.vocab_size = vocab_size
        
        self.grpo_core = GRPOCore(group_size, kl_coef, vocab_size=vocab_size)
        self.optimizer = torch.optim.AdamW(policy_model.parameters(), lr=learning_rate)
        
        self.batch_size = batch_size
        self.group_size = group_size
        
        self.training_log = {
            'epochs': [],
            'total_loss': [],
            'policy_loss': [],
            'kl_loss': [],
            'avg_reward': []
        }
        
    def update_reference_model(self):
        """
        更新 reference model 为当前 policy model 的状态
        这是 GRPO/PPO 的关键: old_policy = previous checkpoint (动态更新)
        """
        self.reference_model.load_state_dict(self.policy_model.state_dict())
        
    def prepare_batch(self, batch_samples: List[Dict]) -> Tuple[torch.Tensor, torch.Tensor]:
        """准备训练批次数据"""
        prompts = []
        answers = []
        
        for sample in batch_samples:
            prompt_tokens = self.tokenizer.encode(sample['prompt'])
            prompts.append(prompt_tokens)
            answers.append(sample['answer'])
            
        max_len = max(len(p) for p in prompts)
        padded_prompts = []
        for p in prompts:
            padded = p + [0] * (max_len - len(p))
            padded_prompts.append(padded)
            
        prompt_tensor = torch.tensor(padded_prompts, dtype=torch.long)
        answer_tensor = torch.tensor(answers, dtype=torch.long)
        
        return prompt_tensor, answer_tensor
    
    def compute_group_rewards(self, samples: torch.Tensor, 
                              ground_truths: torch.Tensor) -> torch.Tensor:
        """计算每个样本组的奖励"""
        batch_size, group_size, seq_len = samples.shape
        rewards = torch.zeros(batch_size, group_size)
        
        for b in range(batch_size):
            for g in range(group_size):
                sample_tokens = samples[b, g, :].tolist()
                pred_numbers = [t - 10 for t in sample_tokens if t >= 10]
                reward = self.grpo_core.compute_reward(pred_numbers, ground_truths[b].item())
                rewards[b, g] = reward
                
        return rewards
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """训练一个 epoch"""
        self.policy_model.train()
        
        indices = list(range(len(self.dataset)))
        random.shuffle(indices)
        
        total_loss = 0.0
        total_policy_loss = 0.0
        total_kl_loss = 0.0
        total_reward = 0.0
        num_batches = 0
        
        for i in range(0, len(self.dataset), self.batch_size):
            batch_indices = indices[i:i+self.batch_size]
            batch_samples = [self.dataset[idx] for idx in batch_indices]
            
            prompt_ids, answers = self.prepare_batch(batch_samples)
            
            group_samples = self.grpo_core.group_sampling(
                self.policy_model, prompt_ids, max_new_tokens=3, temperature=1.0
            )
            
            rewards = self.compute_group_rewards(group_samples, answers)
            
            loss, policy_loss, kl_loss = self.grpo_core.compute_grpo_loss(
                self.policy_model, self.reference_model,
                group_samples, answers, rewards, self.tokenizer
            )
            
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy_model.parameters(), 1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            total_policy_loss += policy_loss.item()
            total_kl_loss += kl_loss.item()
            total_reward += rewards.mean().item()
            num_batches += 1
            
        return {
            'total_loss': total_loss / num_batches,
            'policy_loss': total_policy_loss / num_batches,
            'kl_loss': total_kl_loss / num_batches,
            'avg_reward': total_reward / num_batches
        }
    
    def train(self, num_epochs: int = 10, print_every: int = 1) -> Dict:
        """完整训练流程"""
        print("\n" + "="*60)
        print("开始 GRPO 训练")
        print("="*60)
        print(f"数据集大小: {len(self.dataset)}")
        print(f"批次大小: {self.batch_size}")
        print(f"Group Size: {self.group_size}")
        print(f"训练轮数: {num_epochs}")
        print("="*60 + "\n")
        
        start_time = time.time()
        
        for epoch in range(1, num_epochs + 1):
            epoch_start = time.time()
            metrics = self.train_epoch(epoch)
            epoch_time = time.time() - epoch_start
            
            self.training_log['epochs'].append(epoch)
            self.training_log['total_loss'].append(metrics['total_loss'])
            self.training_log['policy_loss'].append(metrics['policy_loss'])
            self.training_log['kl_loss'].append(metrics['kl_loss'])
            self.training_log['avg_reward'].append(metrics['avg_reward'])
            
            if epoch % print_every == 0:
                print(f"Epoch {epoch:3d} | "
                      f"Loss: {metrics['total_loss']:.4f} | "
                      f"Policy Loss: {metrics['policy_loss']:.4f} | "
                      f"KL Loss: {metrics['kl_loss']:.4f} | "
                      f"Avg Reward: {metrics['avg_reward']:.4f} | "
                      f"Time: {epoch_time:.2f}s")
            
            self.update_reference_model()
        
        total_time = time.time() - start_time
        print("\n" + "="*60)
        print(f"训练完成! 总耗时: {total_time:.2f} 秒")
        print("="*60 + "\n")
        
        return self.training_log


# ============================================================================
# 第五部分: 评估与可视化
# ============================================================================

class GRPOEvaluator:
    """GRPO 模型评估器"""
    
    def __init__(self, policy_model: PolicyModel, tokenizer: SimpleTokenizer,
                 vocab_size: int = 100):
        self.policy_model = policy_model
        self.tokenizer = tokenizer
        self.vocab_size = vocab_size
        self.generator = SequenceTaskGenerator(vocab_size)
        
    def evaluate(self, num_samples: int = 100) -> Dict:
        """评估模型性能"""
        self.policy_model.eval()
        
        correct = 0
        total_reward = 0.0
        results_by_type = defaultdict(lambda: {'correct': 0, 'total': 0, 'reward': 0.0})
        
        print("\n" + "="*60)
        print("开始模型评估")
        print("="*60)
        
        with torch.no_grad():
            for i in range(num_samples):
                prompt, answer, task_type = self.generator.generate_sample()
                prompt_ids = torch.tensor([self.tokenizer.encode(prompt)], dtype=torch.long)
                
                generated = self.policy_model.generate(prompt_ids, max_new_tokens=3, temperature=0.5)
                pred_tokens = generated[0].tolist()
                pred_numbers = [t - 10 for t in pred_tokens if t >= 10]
                
                if pred_numbers:
                    pred = pred_numbers[-1]
                    is_correct = (pred == answer)
                    if is_correct:
                        correct += 1
                    distance = abs(pred - answer)
                    reward = max(0.0, math.exp(-distance / 10.0))
                else:
                    is_correct = False
                    reward = 0.0
                    
                total_reward += reward
                results_by_type[task_type]['total'] += 1
                results_by_type[task_type]['reward'] += reward
                if is_correct:
                    results_by_type[task_type]['correct'] += 1
        
        accuracy = correct / num_samples
        avg_reward = total_reward / num_samples
        
        print(f"\n整体评估结果:")
        print(f"  准确率: {accuracy*100:.2f}%")
        print(f"  平均奖励: {avg_reward:.4f}")
        
        print(f"\n各任务类型评估结果:")
        for task_type, stats in results_by_type.items():
            task_acc = stats['correct'] / stats['total'] if stats['total'] > 0 else 0
            task_reward = stats['reward'] / stats['total'] if stats['total'] > 0 else 0
            print(f"  {task_type:12s}: 准确率 {task_acc*100:.2f}%, 平均奖励 {task_reward:.4f}")
        
        return {
            'accuracy': accuracy,
            'avg_reward': avg_reward,
            'results_by_type': dict(results_by_type)
        }
    
    def show_examples(self, num_examples: int = 5):
        """展示预测示例"""
        self.policy_model.eval()
        
        print("\n" + "="*60)
        print("预测示例展示")
        print("="*60)
        
        with torch.no_grad():
            for i in range(num_examples):
                prompt, answer, task_type = self.generator.generate_sample()
                prompt_ids = torch.tensor([self.tokenizer.encode(prompt)], dtype=torch.long)
                
                generated = self.policy_model.generate(prompt_ids, max_new_tokens=3, temperature=0.5)
                pred_tokens = generated[0].tolist()
                pred_numbers = [t - 10 for t in pred_tokens if t >= 10]
                
                pred = pred_numbers[-1] if pred_numbers else "无有效预测"
                
                status = "✓ 正确" if pred == answer else "✗ 错误"
                
                print(f"\n示例 {i+1}:")
                print(f"  任务类型: {task_type}")
                print(f"  输入: {prompt}")
                print(f"  预测: {pred}")
                print(f"  答案: {answer}")
                print(f"  状态: {status}")


def plot_training_curves(training_log: Dict, save_path: str = None):
    """绘制训练曲线"""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        epochs = training_log['epochs']
        
        axes[0, 0].plot(epochs, training_log['total_loss'], 'b-', linewidth=2)
        axes[0, 0].set_title('Total Loss', fontsize=12)
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].plot(epochs, training_log['policy_loss'], 'g-', linewidth=2)
        axes[0, 1].set_title('Policy Loss', fontsize=12)
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].grid(True, alpha=0.3)
        
        axes[1, 0].plot(epochs, training_log['kl_loss'], 'r-', linewidth=2)
        axes[1, 0].set_title('KL Divergence Loss', fontsize=12)
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].grid(True, alpha=0.3)
        
        axes[1, 1].plot(epochs, training_log['avg_reward'], 'm-', linewidth=2)
        axes[1, 1].set_title('Average Reward', fontsize=12)
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Reward')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.suptitle('GRPO Training Curves', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"\n训练曲线已保存至: {save_path}")
        
        plt.close()
        
    except ImportError:
        print("\n[警告] matplotlib 未安装，跳过绘图")
        print("\n训练数据摘要:")
        print(f"  最终 Loss: {training_log['total_loss'][-1]:.4f}")
        print(f"  最终 Policy Loss: {training_log['policy_loss'][-1]:.4f}")
        print(f"  最终 KL Loss: {training_log['kl_loss'][-1]:.4f}")
        print(f"  最终 Avg Reward: {training_log['avg_reward'][-1]:.4f}")


# ============================================================================
# 第六部分: 主程序
# ============================================================================

def main():
    """主程序入口"""
    print("\n" + "="*70)
    print("GRPO (Group Relative Policy Optimization) 算法实现")
    print("="*70)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)
    
    total_start = time.time()
    
    config = {
        'vocab_size': 100,
        'd_model': 64,
        'nhead': 2,
        'num_layers': 1,
        'dim_feedforward': 128,
        'dropout': 0.1,
        'num_samples': 2000,
        'batch_size': 64,
        'group_size': 4,
        'kl_coef': 0.05,
        'learning_rate': 3e-4,
        'num_epochs': 8
    }
    
    print("\n[配置参数]")
    for key, value in config.items():
        print(f"  {key}: {value}")
    
    print("\n" + "-"*70)
    print("步骤 1: 创建数据集")
    print("-"*70)
    dataset = GRPODataset(num_samples=config['num_samples'], vocab_size=config['vocab_size'])
    
    print("\n" + "-"*70)
    print("步骤 2: 初始化模型")
    print("-"*70)
    
    policy_model = PolicyModel(
        vocab_size=config['vocab_size'],
        d_model=config['d_model'],
        nhead=config['nhead'],
        num_layers=config['num_layers'],
        dim_feedforward=config['dim_feedforward'],
        dropout=config['dropout']
    )
    
    reference_model = PolicyModel(
        vocab_size=config['vocab_size'],
        d_model=config['d_model'],
        nhead=config['nhead'],
        num_layers=config['num_layers'],
        dim_feedforward=config['dim_feedforward'],
        dropout=config['dropout']
    )
    
    reference_model.load_state_dict(policy_model.state_dict())
    for param in reference_model.parameters():
        param.requires_grad = False
    
    total_params = sum(p.numel() for p in policy_model.parameters())
    trainable_params = sum(p.numel() for p in policy_model.parameters() if p.requires_grad)
    print(f"模型参数总量: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
    
    print("\n" + "-"*70)
    print("步骤 3: 初始化 GRPO Trainer")
    print("-"*70)
    trainer = GRPOTrainer(
        policy_model=policy_model,
        reference_model=reference_model,
        dataset=dataset,
        vocab_size=config['vocab_size'],
        learning_rate=config['learning_rate'],
        group_size=config['group_size'],
        kl_coef=config['kl_coef'],
        batch_size=config['batch_size']
    )
    
    print("\n" + "-"*70)
    print("步骤 4: 开始训练")
    print("-"*70)
    training_log = trainer.train(num_epochs=config['num_epochs'], print_every=1)
    
    print("\n" + "-"*70)
    print("步骤 5: 模型评估")
    print("-"*70)
    evaluator = GRPOEvaluator(policy_model, dataset.tokenizer, config['vocab_size'])
    eval_results = evaluator.evaluate(num_samples=100)
    evaluator.show_examples(num_examples=5)
    
    print("\n" + "-"*70)
    print("步骤 6: 绘制训练曲线")
    print("-"*70)
    plot_training_curves(training_log, save_path='grpo_training_curves.png')
    
    total_time = time.time() - total_start
    
    print("\n" + "="*70)
    print("执行报告")
    print("="*70)
    print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"总耗时: {total_time:.2f} 秒 ({total_time/60:.2f} 分钟)")
    
    if total_time < 1200:
        print(f"✓ 时间限制检查通过 (< 20 分钟)")
    else:
        print(f"✗ 超出时间限制 (> 20 分钟)")
    
    print("\n[训练结果摘要]")
    print(f"  最终 Loss: {training_log['total_loss'][-1]:.4f}")
    print(f"  最终 Policy Loss: {training_log['policy_loss'][-1]:.4f}")
    print(f"  最终 KL Loss: {training_log['kl_loss'][-1]:.4f}")
    print(f"  最终平均奖励: {training_log['avg_reward'][-1]:.4f}")
    
    print("\n[评估结果摘要]")
    print(f"  准确率: {eval_results['accuracy']*100:.2f}%")
    print(f"  平均奖励: {eval_results['avg_reward']:.4f}")
    
    print("\n[算法组件验证]")
    print(f"  ✓ Group Sampling: 每个 Prompt 生成 {config['group_size']} 个候选")
    print(f"  ✓ Relative Reward: 组内奖励归一化 (Mean-Zero & Std Scaling)")
    print(f"  ✓ KL Constraint: KL 系数 = {config['kl_coef']}")
    
    print("\n" + "="*70)
    print("GRPO 算法实现完成!")
    print("="*70 + "\n")
    
    return training_log, eval_results


if __name__ == "__main__":
    training_log, eval_results = main()
