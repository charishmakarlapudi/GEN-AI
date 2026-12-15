
import torch
import torch.nn as nn

from Model.COMPONENTS.causal_multi_attention import CausalMultiHeadAttention
from Model.COMPONENTS.feed_forward import FeedForward
from Model.COMPONENTS.add_norm import AddNorm


class DecoderBlock(nn.Module):

    def __init__(self, d_model, num_heads, d_ff, dropout_rate=0.1):

        super().__init__()

        # 1. Causal Multi-Head Self-Attention
        self.attention = CausalMultiHeadAttention(
            d_model,
            num_heads,
            dropout_rate
        )

        # 2. Residual Connection + Layer Normalization
        self.add_norm1 = AddNorm(d_model)

        # 3. Feed Forward Network
        self.feed_forward = FeedForward(
            d_model,
            d_ff
        )

        # 4. Residual Connection + Layer Normalization
        self.add_norm2 = AddNorm(d_model)


    def forward(self, x):

        # Step 1: Causal Multi-Head Self-Attention
        attention_output, attention_weights = self.attention(x)

        # Step 2: Add & Norm
        x = self.add_norm1(x, attention_output)

        # Step 3: Feed Forward Network
        ff_output = self.feed_forward(x)

        # Step 4: Add & Norm
        x = self.add_norm2(x, ff_output)

        return x, attention_weights
