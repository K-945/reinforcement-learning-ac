"""
GRPO (Group Relative Policy Optimization) 完整实现
===========================================
基于 PyTorch 的轻量级 GRPO 算法实现，用于数字序列逻辑推理任务。

核心特性：
- Group Sampling: 每个 Prompt 生成 G 个候选回答
- Relative Reward Calculation: 组内奖励归一化
- KL 散度约束: 防止策略偏离参考模型过远
- 轻量级架构: 词嵌入 + Transformer Block

运行环境: CPU only, 20分钟内完成全流程
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import random
import time
from typing import List, Tuple, Dict
import matplotlib.pyplot as plt

# 设置随机种子保证可复现
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(42)

# ============================================
# 第一部分: 数据生成 - 数字序列逻辑推理任务
# ============================================

class SequenceReasoningDataset:
    """
    数字序列逻辑推理数据集 - 简化版

    任务定义:
    - 给定一个数字序列的前 N 项，预测下一个数字
    - 只使用等差数列，降低任务难度

    奖励设计:
    - 完全正确: +1.0
    - 误差为1: +0.5
    - 误差为2: +0.2
    - 其他: 0.0
    """

    def __init__(self, num_samples: int = 2000, seq_length: int = 4, vocab_size: int = 64):
        self.num_samples = num_samples
        self.seq_length = seq_length
        self.vocab_size = vocab_size
        self.data = self._generate_data()

    def _generate_sequence(self) -> Tuple[List[int], int]:
        """生成等差数列，数值范围控制在 vocab_size 内"""
        # 控制范围，确保结果在 vocab_size 内
        max_start = self.vocab_size // 4
        start = random.randint(0, max_start)
        max_diff = (self.vocab_size - start) // (self.seq_length + 2)
        diff = random.randint(1, max(1, max_diff))

        seq = [start + i * diff for i in range(self.seq_length)]
        next_num = start + self.seq_length * diff

        # 确保在范围内
        seq = [min(x, self.vocab_size - 1) for x in seq]
        next_num = min(next_num, self.vocab_size - 1)

        return seq, next_num

    def _generate_data(self) -> List[Dict]:
        """生成完整数据集"""
        data = []

        for i in range(self.num_samples):
            seq, target = self._generate_sequence()

            # 构建输入文本
            prompt = f"{','.join(map(str, seq))}"

            data.append({
                'prompt': prompt,
                'sequence': seq,
                'target': target,
                'seq_type': 'arithmetic'
            })

        return data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]
    
    def get_train_test_split(self, test_ratio=0.1):
        """划分训练集和测试集"""
        test_size = int(len(self.data) * test_ratio)
        train_data = self.data[test_size:]
        test_data = self.data[:test_size]
        return train_data, test_data


# ============================================
# 第二部分: 模型架构 - 轻量级 Transformer
# ============================================

class PositionalEncoding(nn.Module):
    """位置编码模块"""
    def __init__(self, d_model: int, max_len: int = 500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
    
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class TransformerBlock(nn.Module):
    """轻量级 Transformer Block"""
    def __init__(self, d_model: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # 前馈网络
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout)
        )
        
    def forward(self, x, mask=None):
        # 自注意力 + 残差连接
        attn_out, _ = self.attention(x, x, x, attn_mask=mask, need_weights=False)
        x = self.norm1(x + attn_out)
        
        # 前馈网络 + 残差连接
        ff_out = self.ff(x)
        x = self.norm2(x + ff_out)
        
        return x


class GRPOTransformer(nn.Module):
    """
    GRPO 策略网络 - 轻量级 Transformer
    
    架构:
    - 词嵌入层
    - 位置编码
    - 2层 Transformer Block
    - 输出头 (预测下一个数字)
    """
    def __init__(
        self,
        vocab_size: int = 100,
        d_model: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
        max_seq_len: int = 32,
        dropout: float = 0.1
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        
        # 词嵌入层
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len)
        
        # Transformer 层
        self.transformer_layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, dropout)
            for _ in range(num_layers)
        ])
        
        # 输出层
        self.output_norm = nn.LayerNorm(d_model)
        self.output_head = nn.Linear(d_model, vocab_size)
        
        self._init_weights()
        
    def _init_weights(self):
        """初始化权重"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            input_ids: [batch_size, seq_len] 输入序列
            
        Returns:
            logits: [batch_size, vocab_size] 输出 logits
        """
        # 词嵌入 + 位置编码
        x = self.embedding(input_ids) * np.sqrt(self.d_model)
        x = self.pos_encoding(x)
        
        # Transformer 层
        for layer in self.transformer_layers:
            x = layer(x)
        
        # 取最后一个位置的输出
        x = x[:, -1, :]
        x = self.output_norm(x)
        logits = self.output_head(x)
        
        return logits
    
    def generate(self, input_ids: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
        """
        生成预测
        
        Args:
            input_ids: [batch_size, seq_len] 输入序列
            temperature: 采样温度
            
        Returns:
            predictions: [batch_size] 预测的数字
        """
        with torch.no_grad():
            logits = self.forward(input_ids)
            probs = F.softmax(logits / temperature, dim=-1)
            predictions = torch.multinomial(probs, num_samples=1).squeeze(-1)
        return predictions


# ============================================
# 第三部分: GRPO Trainer 核心实现
# ============================================

class GRPOTrainer:
    """
    Group Relative Policy Optimization 训练器

    核心算法:
    1. Group Sampling: 每个 prompt 生成 G 个候选回答
    2. Relative Reward: 组内奖励归一化 (zero-mean, std-scaling)
    3. KL 约束: 限制新旧策略的差异

    损失函数:
    L = -E[ min(ratio * A, clip(ratio) * A) - β * KL(π_θ || π_ref) ]
    ratio = π_θ(a) / π_old(a)
    """
    
    def __init__(
        self,
        model: GRPOTransformer,
        ref_model: GRPOTransformer,
        vocab_size: int = 100,
        group_size: int = 8,           # G: 组大小
        lr: float = 1e-4,
        kl_coef: float = 0.1,          # β: KL 惩罚系数
        clip_eps: float = 0.2,         # PPO 裁剪参数
        temperature: float = 1.0,
        device: str = 'cpu'
    ):
        self.model = model.to(device)
        self.ref_model = ref_model.to(device)
        self.vocab_size = vocab_size
        self.group_size = group_size
        self.kl_coef = kl_coef
        self.clip_eps = clip_eps
        self.temperature = temperature
        self.device = device
        
        # 优化器
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=100)
        
        # 冻结参考模型
        for param in self.ref_model.parameters():
            param.requires_grad = False
        self.ref_model.eval()
        
        # 统计信息
        self.train_stats = {
            'losses': [],
            'rewards': [],
            'kl_divs': [],
            'accuracies': []
        }
    
    def _tokenize_prompt(self, prompt: str, sequence: List[int]) -> torch.Tensor:
        """将 prompt 转换为 token ids"""
        # 简单编码: 序列数字 + 特殊标记
        tokens = [0]  # [START]
        tokens.extend(sequence)  # 序列数字
        tokens.append(1)  # [SEP]
        # 填充到固定长度
        max_len = 16
        if len(tokens) < max_len:
            tokens.extend([2] * (max_len - len(tokens)))  # [PAD]
        else:
            tokens = tokens[:max_len]
        return torch.tensor(tokens, dtype=torch.long)
    
    def _compute_reward(self, prediction: int, target: int) -> float:
        """
        计算奖励 - 更细粒度的奖励

        奖励规则:
        - 完全正确: +1.0
        - 误差为1: +0.5
        - 误差为2: +0.2
        - 其他: 0.0
        """
        diff = abs(prediction - target)
        if diff == 0:
            return 1.0
        elif diff == 1:
            return 0.5
        elif diff == 2:
            return 0.2
        return 0.0
    
    def _group_sampling(self, prompt_data: Dict) -> Tuple[torch.Tensor, torch.Tensor, List[int], List[float]]:
        """
        Group Sampling: 为单个 prompt 生成 G 个候选回答
        
        Returns:
            input_ids: [G, seq_len] 重复的输入
            predictions: [G] 生成的预测
            prediction_list: list of int
            rewards: list of float
        """
        # 准备输入
        input_ids = self._tokenize_prompt(
            prompt_data['prompt'], 
            prompt_data['sequence']
        ).unsqueeze(0).to(self.device)
        
        # 重复 G 次
        input_ids = input_ids.repeat(self.group_size, 1)
        
        # 生成 G 个候选
        predictions = self.model.generate(input_ids, self.temperature)
        prediction_list = predictions.cpu().tolist()
        
        # 计算奖励
        target = prompt_data['target']
        rewards = [self._compute_reward(pred, target) for pred in prediction_list]
        
        return input_ids, predictions, prediction_list, rewards
    
    def _compute_relative_rewards(self, rewards: List[float]) -> torch.Tensor:
        """
        Relative Reward Calculation
        
        对组内奖励进行归一化:
        - 减去均值 (zero-mean)
        - 除以标准差 (std-scaling)
        """
        rewards_tensor = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        mean_reward = rewards_tensor.mean()
        std_reward = rewards_tensor.std() + 1e-8  # 防止除零
        relative_rewards = (rewards_tensor - mean_reward) / std_reward
        return relative_rewards
    
    def _compute_kl_divergence(self, logits: torch.Tensor, ref_logits: torch.Tensor) -> torch.Tensor:
        """
        计算 KL 散度
        
        KL(π_θ || π_ref) = Σ π_θ(x) * log(π_θ(x) / π_ref(x))
        """
        log_probs = F.log_softmax(logits, dim=-1)
        ref_log_probs = F.log_softmax(ref_logits, dim=-1)
        ref_probs = F.softmax(ref_logits, dim=-1)
        
        # KL = Σ ref_probs * (ref_log_probs - log_probs)
        kl = (ref_probs * (ref_log_probs - log_probs)).sum(dim=-1)
        return kl
    
    def _grpo_loss(
        self,
        input_ids: torch.Tensor,
        predictions: torch.Tensor,
        relative_rewards: torch.Tensor,
        old_logits: torch.Tensor = None
    ) -> Tuple[torch.Tensor, Dict]:
        """
        计算 GRPO 损失

        L = -E[ ratio * A - β * KL ]
        ratio = π_θ(a) / π_old(a)  # 注意：使用 old_policy 而非 ref_policy
        """
        # 当前策略的 logits
        logits = self.model(input_ids)  # [G, vocab_size]
        log_probs = F.log_softmax(logits, dim=-1)

        # 参考策略的 logits (用于 KL 惩罚)
        with torch.no_grad():
            ref_logits = self.ref_model(input_ids)
            ref_log_probs = F.log_softmax(ref_logits, dim=-1)

        # 获取选中动作的概率
        batch_size = predictions.size(0)
        selected_log_probs = log_probs[range(batch_size), predictions]

        # 计算 ratio = π_θ / π_old
        if old_logits is not None:
            with torch.no_grad():
                old_log_probs = F.log_softmax(old_logits, dim=-1)
                old_selected_log_probs = old_log_probs[range(batch_size), predictions]
            # ratio = π_θ(a) / π_old(a)
            ratio = torch.exp(selected_log_probs - old_selected_log_probs)

            # PPO 裁剪
            clipped_ratio = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps)
            policy_loss = -torch.min(
                ratio * relative_rewards,
                clipped_ratio * relative_rewards
            ).mean()
        else:
            # 第一次更新时，old_policy = ref_policy
            selected_ref_log_probs = ref_log_probs[range(batch_size), predictions]
            ratio = torch.exp(selected_log_probs - selected_ref_log_probs)
            policy_loss = -(ratio * relative_rewards).mean()

        # KL 散度惩罚 (与参考模型)
        kl_div = self._compute_kl_divergence(logits, ref_logits).mean()
        
        # 总损失
        loss = policy_loss + self.kl_coef * kl_div
        
        stats = {
            'policy_loss': policy_loss.item(),
            'kl_div': kl_div.item(),
            'ratio_mean': ratio.mean().item(),
            'ratio_std': ratio.std().item()
        }
        
        return loss, stats
    
    def train_step(self, batch_data: List[Dict]) -> Dict:
        """
        单步训练

        对每个 prompt:
        1. Group Sampling 生成 G 个候选 (使用 old_policy)
        2. 计算奖励并归一化
        3. 计算 GRPO 损失并更新
        """
        self.model.eval()  # 先设为 eval 模式进行采样

        # 第一阶段：收集数据（使用 old_policy）
        batch_inputs = []
        batch_predictions = []
        batch_rewards = []
        batch_old_logits = []

        with torch.no_grad():
            for prompt_data in batch_data:
                # Group Sampling (使用当前模型作为 old_policy)
                input_ids, predictions, pred_list, rewards = self._group_sampling(prompt_data)

                # 保存 old_policy 的 logits
                old_logits = self.model(input_ids)

                batch_inputs.append(input_ids)
                batch_predictions.append(predictions)
                batch_rewards.append(rewards)
                batch_old_logits.append(old_logits)

        # 第二阶段：更新策略
        self.model.train()
        self.optimizer.zero_grad()

        total_loss = 0
        total_rewards = []
        total_kl = 0
        correct_count = 0
        total_count = 0

        for i, prompt_data in enumerate(batch_data):
            input_ids = batch_inputs[i]
            predictions = batch_predictions[i]
            rewards = batch_rewards[i]
            old_logits = batch_old_logits[i]

            # 计算相对奖励
            relative_rewards = self._compute_relative_rewards(rewards)

            # 计算损失（传入 old_logits 启用 PPO clip）
            loss, stats = self._grpo_loss(input_ids, predictions, relative_rewards, old_logits)

            # 累积梯度
            loss = loss / len(batch_data)
            loss.backward()

            total_loss += loss.item() * len(batch_data)
            total_rewards.extend(rewards)
            total_kl += stats['kl_div']

            # 统计准确率
            target = prompt_data['target']
            correct_count += sum(1 for p in predictions.cpu().tolist() if p == target)
            total_count += len(predictions)

        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

        # 更新参数
        self.optimizer.step()
        self.scheduler.step()

        # 更新参考模型 (定期同步)
        self._update_ref_model()

        avg_reward = np.mean(total_rewards)
        accuracy = correct_count / total_count if total_count > 0 else 0

        return {
            'loss': total_loss,
            'avg_reward': avg_reward,
            'kl_div': total_kl / len(batch_data),
            'accuracy': accuracy,
            'reward_std': np.std(total_rewards)
        }
    
    def _update_ref_model(self, tau: float = 0.1):
        """软更新参考模型"""
        for param, ref_param in zip(self.model.parameters(), self.ref_model.parameters()):
            ref_param.data = tau * param.data + (1 - tau) * ref_param.data
    
    def evaluate(self, test_data: List[Dict], num_samples: int = 100) -> Dict:
        """评估模型性能"""
        self.model.eval()
        
        if len(test_data) > num_samples:
            eval_data = random.sample(test_data, num_samples)
        else:
            eval_data = test_data
        
        correct = 0
        total_reward = 0
        
        with torch.no_grad():
            for data in eval_data:
                input_ids = self._tokenize_prompt(
                    data['prompt'], 
                    data['sequence']
                ).unsqueeze(0).to(self.device)
                
                prediction = self.model.generate(input_ids, temperature=0.5).item()
                target = data['target']
                
                if prediction == target:
                    correct += 1
                total_reward += self._compute_reward(prediction, target)
        
        accuracy = correct / len(eval_data)
        avg_reward = total_reward / len(eval_data)
        
        return {
            'accuracy': accuracy,
            'avg_reward': avg_reward,
            'num_samples': len(eval_data)
        }
    
    def train(self, train_data: List[Dict], test_data: List[Dict], epochs: int = 10, batch_size: int = 8):
        """
        完整训练流程
        
        Args:
            train_data: 训练数据
            test_data: 测试数据
            epochs: 训练轮数
            batch_size: 每批处理的 prompt 数量
        """
        print("=" * 60)
        print("开始 GRPO 训练")
        print(f"训练样本数: {len(train_data)}")
        print(f"测试样本数: {len(test_data)}")
        print(f"Group Size (G): {self.group_size}")
        print(f"KL 系数 (β): {self.kl_coef}")
        print(f"学习率: {self.optimizer.defaults['lr']}")
        print("=" * 60)
        
        start_time = time.time()
        
        for epoch in range(epochs):
            epoch_start = time.time()
            
            # 随机打乱数据
            random.shuffle(train_data)
            
            # 按 batch 训练
            epoch_losses = []
            epoch_rewards = []
            epoch_accs = []
            
            for i in range(0, len(train_data), batch_size):
                batch = train_data[i:i + batch_size]
                stats = self.train_step(batch)
                
                epoch_losses.append(stats['loss'])
                epoch_rewards.append(stats['avg_reward'])
                epoch_accs.append(stats['accuracy'])
            
            # 记录统计信息
            avg_loss = np.mean(epoch_losses)
            avg_reward = np.mean(epoch_rewards)
            avg_acc = np.mean(epoch_accs)
            
            self.train_stats['losses'].append(avg_loss)
            self.train_stats['rewards'].append(avg_reward)
            self.train_stats['accuracies'].append(avg_acc)
            
            # 评估
            eval_stats = self.evaluate(test_data)
            
            epoch_time = time.time() - epoch_start
            
            print(f"Epoch [{epoch+1}/{epochs}] | "
                  f"Loss: {avg_loss:.4f} | "
                  f"Train Reward: {avg_reward:.4f} | "
                  f"Train Acc: {avg_acc:.4f} | "
                  f"Eval Acc: {eval_stats['accuracy']:.4f} | "
                  f"Eval Reward: {eval_stats['avg_reward']:.4f} | "
                  f"Time: {epoch_time:.2f}s")
        
        total_time = time.time() - start_time
        print("=" * 60)
        print(f"训练完成! 总耗时: {total_time:.2f}s ({total_time/60:.2f}min)")
        print("=" * 60)
        
        return self.train_stats


# ============================================
# 第四部分: 评估与可视化
# ============================================

def plot_training_stats(stats: Dict, save_path: str = 'training_stats.png'):
    """绘制训练统计图"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Loss
    axes[0, 0].plot(stats['losses'])
    axes[0, 0].set_title('Training Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].grid(True)
    
    # Reward
    axes[0, 1].plot(stats['rewards'])
    axes[0, 1].set_title('Average Reward')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Reward')
    axes[0, 1].grid(True)
    
    # Accuracy
    axes[1, 0].plot(stats['accuracies'])
    axes[1, 0].set_title('Training Accuracy')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Accuracy')
    axes[1, 0].grid(True)
    
    # Combined
    ax2 = axes[1, 1]
    ax2.plot(stats['rewards'], 'b-', label='Reward')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Reward', color='b')
    ax2.tick_params(axis='y', labelcolor='b')
    
    ax3 = ax2.twinx()
    ax3.plot(stats['accuracies'], 'r-', label='Accuracy')
    ax3.set_ylabel('Accuracy', color='r')
    ax3.tick_params(axis='y', labelcolor='r')
    
    axes[1, 1].set_title('Reward & Accuracy')
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"训练统计图已保存至: {save_path}")


def test_model_examples(model: GRPOTransformer, test_data: List[Dict], num_examples: int = 10):
    """测试模型示例"""
    print("\n" + "=" * 60)
    print("模型预测示例")
    print("=" * 60)
    
    model.eval()
    samples = random.sample(test_data, min(num_examples, len(test_data)))
    
    correct_count = 0
    
    for i, data in enumerate(samples, 1):
        input_ids = model.embedding.weight.new_zeros(1, 16, dtype=torch.long)
        tokens = [0] + data['sequence'] + [1]
        if len(tokens) < 16:
            tokens.extend([2] * (16 - len(tokens)))
        else:
            tokens = tokens[:16]
        input_ids[0] = torch.tensor(tokens, dtype=torch.long)
        
        with torch.no_grad():
            prediction = model.generate(input_ids, temperature=0.1).item()
        
        target = data['target']
        is_correct = prediction == target
        if is_correct:
            correct_count += 1
        
        status = "✓" if is_correct else "✗"
        print(f"{i}. {data['prompt']}")
        print(f"   类型: {data['seq_type']}, 目标: {target}, 预测: {prediction} {status}")
        print()
    
    print(f"示例准确率: {correct_count}/{num_examples} = {correct_count/num_examples:.2%}")


def print_model_info(model: GRPOTransformer):
    """打印模型信息"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print("\n" + "=" * 60)
    print("模型信息")
    print("=" * 60)
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    print(f"模型大小: {total_params * 4 / 1024 / 1024:.2f} MB (float32)")
    print("=" * 60)


# ============================================
# 第五部分: 主函数
# ============================================

def main():
    """主函数 - 完整 GRPO 训练流程"""

    # 配置参数 - 优化版
    CONFIG = {
        'vocab_size': 64,        # 词汇表大小 (减小预测空间)
        'd_model': 128,          # 嵌入维度 (增大模型容量)
        'num_layers': 3,         # Transformer 层数
        'num_heads': 4,          # 注意力头数
        'group_size': 8,         # G: 组大小
        'kl_coef': 0.05,         # β: KL 惩罚系数 (减小)
        'lr': 1e-3,              # 学习率 (增大)
        'epochs': 10,            # 训练轮数 (减少)
        'batch_size': 32,        # batch 大小 (增大)
        'num_samples': 2000,     # 数据样本数 (减少)
        'device': 'cpu'          # 运行设备
    }
    
    print("\n" + "=" * 60)
    print("GRPO (Group Relative Policy Optimization) 训练")
    print("=" * 60)
    print("配置参数:")
    for k, v in CONFIG.items():
        print(f"  {k}: {v}")
    print("=" * 60)
    
    # 设置设备
    device = torch.device(CONFIG['device'])
    print(f"使用设备: {device}")
    
    # 1. 生成数据集
    print("\n[1/5] 生成数据集...")
    dataset = SequenceReasoningDataset(
        num_samples=CONFIG['num_samples'],
        vocab_size=CONFIG['vocab_size']
    )
    train_data, test_data = dataset.get_train_test_split(test_ratio=0.1)
    print(f"训练集: {len(train_data)} 条")
    print(f"测试集: {len(test_data)} 条")
    
    # 2. 创建模型
    print("\n[2/5] 创建模型...")
    model = GRPOTransformer(
        vocab_size=CONFIG['vocab_size'],
        d_model=CONFIG['d_model'],
        num_layers=CONFIG['num_layers'],
        num_heads=CONFIG['num_heads']
    )
    
    # 参考模型 (初始与主模型相同)
    ref_model = GRPOTransformer(
        vocab_size=CONFIG['vocab_size'],
        d_model=CONFIG['d_model'],
        num_layers=CONFIG['num_layers'],
        num_heads=CONFIG['num_heads']
    )
    ref_model.load_state_dict(model.state_dict())
    
    print_model_info(model)
    
    # 3. 创建训练器
    print("\n[3/5] 初始化 GRPO 训练器...")
    trainer = GRPOTrainer(
        model=model,
        ref_model=ref_model,
        vocab_size=CONFIG['vocab_size'],
        group_size=CONFIG['group_size'],
        lr=CONFIG['lr'],
        kl_coef=CONFIG['kl_coef'],
        device=device
    )
    
    # 4. 训练
    print("\n[4/5] 开始训练...")
    stats = trainer.train(
        train_data=train_data,
        test_data=test_data,
        epochs=CONFIG['epochs'],
        batch_size=CONFIG['batch_size']
    )
    
    # 5. 评估与可视化
    print("\n[5/5] 评估与可视化...")
    
    # 最终评估
    final_eval = trainer.evaluate(test_data)
    print("\n最终评估结果:")
    print(f"  测试准确率: {final_eval['accuracy']:.4f} ({final_eval['accuracy']:.2%})")
    print(f"  平均奖励: {final_eval['avg_reward']:.4f}")
    
    # 测试示例
    test_model_examples(model, test_data, num_examples=10)
    
    # 绘制训练统计
    plot_training_stats(stats)
    
    # 保存模型
    model_path = 'grpo_model.pt'
    torch.save(model.state_dict(), model_path)
    print(f"\n模型已保存至: {model_path}")
    
    print("\n" + "=" * 60)
    print("GRPO 训练流程完成!")
    print("=" * 60)
    
    return model, stats, final_eval


if __name__ == "__main__":
    model, stats, final_eval = main()
