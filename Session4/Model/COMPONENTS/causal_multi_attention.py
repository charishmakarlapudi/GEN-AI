import torch
import torch.nn as nn
import math


class CausalMultiHeadAttention(nn.Module):

    def __init__(self, d_model, num_heads, dropout_rate=0.1):

        super().__init__()

        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)

        self.output_projection = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):

        batch_size, seq_len, _ = x.shape

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        Q = Q.view(batch_size, seq_len, self.num_heads,
                   self.head_dim).transpose(1, 2)

        K = K.view(batch_size, seq_len, self.num_heads,
                   self.head_dim).transpose(1, 2)

        V = V.view(batch_size, seq_len, self.num_heads,
                   self.head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1))
        scores = scores / math.sqrt(self.head_dim)

        causal_mask = torch.triu(
            torch.ones(
                seq_len, seq_len,
                device=x.device,
                dtype=torch.bool
            ),
            diagonal=1
        )

        scores = scores.masked_fill(causal_mask, float('-inf'))

        attention_weights = torch.softmax(scores, dim=-1)

        attention_weights = self.dropout(attention_weights)

        context = torch.matmul(attention_weights, V)

        context = context.transpose(1, 2).contiguous()

        context = context.view(
            batch_size, seq_len, self.d_model
        )

        output = self.output_projection(context)

        return output, attention_weights