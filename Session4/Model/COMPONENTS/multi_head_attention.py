
import torch
import torch.nn as nn
import math
from pathlib import Path


class MultiHeadSelfAttention(nn.Module):

    def __init__(self, d_model, num_heads):

        super().__init__()

        assert d_model % num_heads == 0, \
            "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Query, Key and Value projections
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)

        # Output projection
        self.W_O = nn.Linear(d_model, d_model)

    def forward(self, X, padding_mask=None):

        batch_size, seq_len, d_model = X.shape

        # 1. Generate Q, K and V
        Q = self.W_Q(X)
        K = self.W_K(X)
        V = self.W_V(X)

        # 2. Split into multiple heads
        Q = Q.view(
            batch_size, seq_len, self.num_heads, self.d_k
        ).transpose(1, 2)

        K = K.view(
            batch_size, seq_len, self.num_heads, self.d_k
        ).transpose(1, 2)

        V = V.view(
            batch_size, seq_len, self.num_heads, self.d_k
        ).transpose(1, 2)

        # 3. Calculate attention scores
        K_transposed = K.transpose(-2, -1)

        attention_scores = torch.matmul(Q, K_transposed)

        # 4. Scale attention scores
        scaled_scores = attention_scores / math.sqrt(self.d_k)

        # 5. Apply padding mask, if provided
        if padding_mask is not None:

            # Shape: [batch_size, 1, 1, seq_len]
            padding_mask = padding_mask.unsqueeze(1).unsqueeze(2)

            scaled_scores = scaled_scores.masked_fill(
                padding_mask == 0,
                float("-inf")
            )

        # 6. Apply Softmax
        attention_weights = torch.softmax(
            scaled_scores, dim=-1
        )

        # 7. Multiply attention weights by V
        head_outputs = torch.matmul(attention_weights, V)

        # 8. Concatenate attention heads
        concatenated = head_outputs.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.d_model
        )

        # 9. Final output projection
        output = self.W_O(concatenated)

        return output, attention_weights


# --------------------------------------------------
# Test Multi-Head Self-Attention with Padding Mask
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

    batch_size, seq_len, d_model = X.shape

    num_heads = 4

    # Create a padding mask
    # All positions are actual tokens in this test
    padding_mask = torch.ones(batch_size, seq_len)

    # Introduce padding in the last five positions for testing
    padding_mask[:, -5:] = 0

    # Create Multi-Head Self-Attention
    model = MultiHeadSelfAttention(d_model, num_heads)

    # Forward pass with padding mask
    output, attention_weights = model(X, padding_mask)

    print("Input shape:", X.shape)
    print("Padding mask shape:", padding_mask.shape)
    print("Number of heads:", num_heads)

    print("Attention weights shape:", attention_weights.shape)
    print("Final output shape:", output.shape)

    # Verify that padded positions receive zero attention
    print(
        "Attention to padded positions:",
        attention_weights[0, 0, 0, -5:]
    )

    print("\nMulti-Head Self-Attention with Padding Mask completed.")
