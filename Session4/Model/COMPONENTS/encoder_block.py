import torch
import torch.nn as nn
from pathlib import Path

from Model.COMPONENTS.multi_head_attention import MultiHeadSelfAttention
from Model.COMPONENTS.feed_forward import FeedForward
from Model.COMPONENTS.add_norm import AddNorm


# --------------------------------------------------
# 1. Transformer Encoder Block
# --------------------------------------------------

class TransformerEncoderBlock(nn.Module):

    def __init__(self, d_model, num_heads, d_ff, dropout_rate=0.1):

        super().__init__()

        # Multi-Head Self-Attention
        self.attention = MultiHeadSelfAttention(
            d_model, num_heads
        )

        # Feed-Forward Network
        self.feed_forward = FeedForward(
            d_model, d_ff
        )

        # Residual Connection and Layer Normalization
        self.add_norm1 = AddNorm(d_model)
        self.add_norm2 = AddNorm(d_model)

        # Dropout
        self.dropout1 = nn.Dropout(dropout_rate)
        self.dropout2 = nn.Dropout(dropout_rate)

    def forward(self, X, padding_mask=None):

        # 1. Multi-Head Self-Attention
        attention_output, attention_weights = self.attention(
            X, padding_mask
        )

        # 2. Dropout
        attention_output = self.dropout1(attention_output)

        # 3. Residual Connection and Layer Normalization
        X = self.add_norm1(X, attention_output)

        # 4. Feed-Forward Network
        ff_output = self.feed_forward(X)

        # 5. Dropout
        ff_output = self.dropout2(ff_output)

        # 6. Residual Connection and Layer Normalization
        output = self.add_norm2(X, ff_output)

        return output, attention_weights


# --------------------------------------------------
# 2. Test Transformer Encoder Block
# --------------------------------------------------

if __name__ == "__main__":

    BASE_DIR = Path(__file__).resolve().parent.parent

    EMBEDDING_FILE = (
        BASE_DIR / "EMBEDDINGS" / "output" / "all_embeddings.pt"
    )

    all_embeddings = torch.load(
        EMBEDDING_FILE,
        map_location="cpu",
        weights_only=False
    )

    # Select one story for testing
    story = all_embeddings["story_1"]

    X = story["final_embeddings"].unsqueeze(0)

    # Model configuration
    d_model = X.shape[-1]
    num_heads = 4
    d_ff = 4 * d_model

    # Create padding mask
    batch_size, seq_len, _ = X.shape
    padding_mask = torch.ones(batch_size, seq_len)

    # Create Transformer Encoder Block
    encoder_block = TransformerEncoderBlock(
        d_model,
        num_heads,
        d_ff
    )

    # Evaluation mode disables dropout
    encoder_block.eval()

    # Forward pass
    with torch.no_grad():

        output, attention_weights = encoder_block(
            X, padding_mask
        )

    print("Input shape:", X.shape)
    print("Attention weights shape:", attention_weights.shape)
    print("Encoder block output shape:", output.shape)

    print("\nTransformer Encoder Block completed.")