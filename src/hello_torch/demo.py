"""
下面提供一个使用 PyTorch 实现的简单 Transformer 模型训练与推理示例。
该示例使用随机生成的模拟数据，演示了序列到序列（seq2seq）任务的完整流程，包括模型定义、训练循环和推理（生成）函数。
代码包含详细注释，便于理解。

代码说明
模型结构：使用 PyTorch 内置的 nn.Transformer 构建标准的编码器-解码器 Transformer，包含词嵌入、位置编码、全连接输出层。
掩码处理：解码器自注意力使用上三角掩码防止信息泄露，同时支持填充符掩码（此处假设填充符为 0）。
数据模拟：随机生成整数序列作为源和目标，没有实际语义，但足以演示训练流程。
训练循环：采用教师强制（teacher forcing），解码器输入为目标序列右移一位，损失计算使用交叉熵。
推理：实现贪心解码，逐个生成目标 token，直到达到最大长度或生成结束符。
该示例可直接运行，但在实际大模型训练中，需使用更大规模的数据、分布式训练、混合精度等技术，这里仅作为基础框架演示。
"""

import math
import random

import torch
import torch.nn as nn
import torch.optim as optim

# 设置随机种子，保证可复现性
torch.manual_seed(42)
random.seed(42)

# --------------------------
# 1. 定义 Transformer 模型
# --------------------------
class PositionalEncoding(nn.Module):
    """位置编码，为输入序列加入位置信息"""

    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # 形状 (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x):
        # x: (batch_size, seq_len, d_model)
        return x + self.pe[:, : x.size(1), :]


class TransformerModel(nn.Module):
    """基于 PyTorch 内置 Transformer 的 seq2seq 模型"""

    def __init__(
        self,
        src_vocab_size,
        tgt_vocab_size,
        d_model=512,
        nhead=8,
        num_encoder_layers=6,
        num_decoder_layers=6,
        dim_feedforward=2048,
        dropout=0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,  # 使用 batch_first 便于理解
        )
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)

    def forward(
        self,
        src,
        tgt,
        src_mask=None,
        tgt_mask=None,
        src_padding_mask=None,
        tgt_padding_mask=None,
        memory_key_padding_mask=None,
    ):
        # src: (batch_size, src_seq_len)
        # tgt: (batch_size, tgt_seq_len)
        src_emb = self.pos_encoder(self.src_embedding(src) * math.sqrt(self.d_model))
        tgt_emb = self.pos_encoder(self.tgt_embedding(tgt) * math.sqrt(self.d_model))
        output = self.transformer(
            src=src_emb,
            tgt=tgt_emb,
            src_mask=src_mask,
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_padding_mask,
            tgt_key_padding_mask=tgt_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )
        return self.fc_out(output)  # (batch_size, tgt_seq_len, tgt_vocab_size)


# --------------------------
# 2. 辅助函数：生成掩码
# --------------------------
def generate_square_subsequent_mask(sz):
    """生成上三角掩码，用于解码器自注意力，防止看到未来信息。
    bool 类型（True 表示屏蔽），与 key_padding_mask 的类型保持一致。"""
    mask = torch.triu(torch.ones(sz, sz, dtype=torch.bool), diagonal=1)
    return mask


# --------------------------
# 3. 准备模拟数据
# --------------------------
SRC_VOCAB_SIZE = 100
TGT_VOCAB_SIZE = 100
D_MODEL = 128  # 减小模型尺寸以便快速演示
NHEAD = 4
NUM_ENCODER_LAYERS = 2
NUM_DECODER_LAYERS = 2
DIM_FEEDFORWARD = 256
DROPOUT = 0.1
BATCH_SIZE = 32
SRC_SEQ_LEN = 10
TGT_SEQ_LEN = 12
NUM_EPOCHS = 5

# 随机生成源序列和目标序列（模拟数据，不包含实际语义）
src_data = torch.randint(1, SRC_VOCAB_SIZE, (1000, SRC_SEQ_LEN))  # 1000个样本
tgt_data = torch.randint(1, TGT_VOCAB_SIZE, (1000, TGT_SEQ_LEN))


# 构造 DataLoader（简单示例直接按批次切片）
def get_batch(batch_size):
    indices = torch.randint(0, src_data.size(0), (batch_size,))
    src_batch = src_data[indices]
    tgt_batch = tgt_data[indices]
    return src_batch, tgt_batch


# --------------------------
# 4. 初始化模型、损失函数、优化器
# --------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = TransformerModel(
    src_vocab_size=SRC_VOCAB_SIZE,
    tgt_vocab_size=TGT_VOCAB_SIZE,
    d_model=D_MODEL,
    nhead=NHEAD,
    num_encoder_layers=NUM_ENCODER_LAYERS,
    num_decoder_layers=NUM_DECODER_LAYERS,
    dim_feedforward=DIM_FEEDFORWARD,
    dropout=DROPOUT,
).to(device)

criterion = nn.CrossEntropyLoss(ignore_index=0)  # 假设0为填充符
optimizer = optim.Adam(model.parameters(), lr=0.0001, betas=(0.9, 0.98), eps=1e-9)

# --------------------------
# 5. 训练循环
# --------------------------
model.train()
for epoch in range(NUM_EPOCHS):
    total_loss = 0
    num_batches = 50  # 每个epoch训练50个随机批次
    for _ in range(num_batches):
        src_batch, tgt_batch = get_batch(BATCH_SIZE)
        src_batch = src_batch.to(device)
        tgt_batch = tgt_batch.to(device)

        # 准备解码器输入（右移一位，起始符为0）和输出目标
        tgt_input = tgt_batch[:, :-1]  # 去掉最后一个token
        tgt_output = tgt_batch[:, 1:]  # 预测从第二个token开始

        # 生成掩码
        tgt_mask = generate_square_subsequent_mask(tgt_input.size(1)).to(device)
        src_padding_mask = (src_batch == 0).to(device)
        tgt_padding_mask = (tgt_input == 0).to(device)

        # 前向传播
        optimizer.zero_grad()
        output = model(
            src_batch,
            tgt_input,
            src_mask=None,
            tgt_mask=tgt_mask,
            src_padding_mask=src_padding_mask,
            tgt_padding_mask=tgt_padding_mask,
            memory_key_padding_mask=src_padding_mask,
        )
        # output: (batch_size, tgt_seq_len-1, tgt_vocab_size)
        output = output.reshape(-1, TGT_VOCAB_SIZE)
        tgt_output = tgt_output.reshape(-1)
        loss = criterion(output, tgt_output)

        # 反向传播
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / num_batches
    print(f"Epoch {epoch + 1}/{NUM_EPOCHS}, Average Loss: {avg_loss:.4f}")

print("训练完成！")


# --------------------------
# 6. 推理（生成）函数
# --------------------------
def greedy_decode(model, src, max_len, start_symbol=0, end_symbol=1, device="cpu"):
    """
    使用贪心解码生成目标序列
    src: (1, src_seq_len) 单个源序列
    """
    model.eval()
    src = src.to(device)
    src_padding_mask = (src == 0).to(device)

    # 编码器输出（记忆）
    memory = model.transformer.encoder(
        model.pos_encoder(model.src_embedding(src) * math.sqrt(model.d_model)),
        src_key_padding_mask=src_padding_mask,
    )

    # 解码器输入起始符
    ys = torch.ones(1, 1).fill_(start_symbol).type_as(src).to(device)

    for i in range(max_len - 1):
        tgt_mask = generate_square_subsequent_mask(ys.size(1)).to(device)
        tgt_emb = model.pos_encoder(model.tgt_embedding(ys) * math.sqrt(model.d_model))
        out = model.transformer.decoder(
            tgt=tgt_emb,
            memory=memory,
            tgt_mask=tgt_mask,
            memory_key_padding_mask=src_padding_mask,
        )
        prob = model.fc_out(out[:, -1, :])  # 取最后一个时间步的输出
        _, next_word = torch.max(prob, dim=1)
        next_word = next_word.item()

        ys = torch.cat([ys, torch.ones(1, 1).type_as(src).fill_(next_word)], dim=1)

        if next_word == end_symbol:
            break

    return ys.squeeze(0).tolist()


# 测试推理
model.eval()
test_src = torch.randint(1, SRC_VOCAB_SIZE, (1, SRC_SEQ_LEN)).to(device)
generated_seq = greedy_decode(model, test_src, max_len=20, device=device)
print("生成的序列（token id）:", generated_seq)
