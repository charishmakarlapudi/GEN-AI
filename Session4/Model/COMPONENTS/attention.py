import torch
import torch.nn as nn
import math
from pathlib import Path

# --------------------------------------------------
# 1. Load previously generated embeddings
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

EMBEDDING_FILE = (
    BASE_DIR / "EMBEDDINGS" / "output" / "all_embeddings.pt"
)

all_embeddings = torch.load(
    EMBEDDING_FILE,
    map_location="cpu",
    weights_only=False
)

# --------------------------------------------------
# 2. Select one story for demonstration
# --------------------------------------------------

story = all_embeddings["story_1"]

# --------------------------------------------------
# 3. Retrieve its embeddings
# --------------------------------------------------

X = story["final_embeddings"]

# Add batch dimension
X = X.unsqueeze(0)

# --------------------------------------------------
# 4. Get dimensions
# --------------------------------------------------

batch_size, seq_len, d_model = X.shape

print("Tokens:", story["tokens"])
print("Token IDs:", story["token_ids"])
print("\nInput embedding shape:", X.shape)

# --------------------------------------------------
# 5. Define Query, Key and Value projections
# --------------------------------------------------

W_Q = nn.Linear(d_model, d_model)
W_K = nn.Linear(d_model, d_model)
W_V = nn.Linear(d_model, d_model)

# --------------------------------------------------
# 6. Generate Q, K and V
# --------------------------------------------------

Q = W_Q(X)
K = W_K(X)
V = W_V(X)

print("\nQuery shape:", Q.shape)
print("Key shape:", K.shape)
print("Value shape:", V.shape)

# --------------------------------------------------
# 7. Transpose Key
# --------------------------------------------------

K_transposed = K.transpose(-2, -1)

print("\nK transposed shape:", K_transposed.shape)

# --------------------------------------------------
# 8. Calculate attention scores
# --------------------------------------------------

attention_scores = torch.matmul(Q, K_transposed)

print("Attention scores shape:", attention_scores.shape)

# --------------------------------------------------
# 9. Scale attention scores
# --------------------------------------------------

d_k = K.shape[-1]

scaled_scores = attention_scores / math.sqrt(d_k)

print("Scaled scores shape:", scaled_scores.shape)

# --------------------------------------------------
# 10. Apply Softmax to obtain attention weights
# --------------------------------------------------

attention_weights = torch.softmax(scaled_scores, dim=-1)

print("Attention weights shape:", attention_weights.shape)

print(
    "Sum of attention weights for first token:",
    attention_weights[0, 0, :].sum().item()
)

# --------------------------------------------------
# 11. Multiply attention weights by V
# --------------------------------------------------

attention_output = torch.matmul(attention_weights, V)

print("\nFinal Attention Output shape:", attention_output.shape)

# --------------------------------------------------
# 12. Display final result
# --------------------------------------------------

print("\nScaled Dot-Product Attention completed.")