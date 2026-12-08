import torch
import torch.nn as nn
from pathlib import Path


# --------------------------------------------------
# 1. Position-wise Feed-Forward Network
# --------------------------------------------------

class FeedForward(nn.Module):

    def __init__(self, d_model, d_ff):

        super().__init__()

        # First linear transformation
        self.linear1 = nn.Linear(d_model, d_ff)

        # ReLU activation
        self.relu = nn.ReLU()

        # Second linear transformation
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, X):

        # First linear layer
        hidden = self.linear1(X)

        # Apply ReLU
        hidden = self.relu(hidden)

        # Second linear layer
        output = self.linear2(hidden)

        return output


# --------------------------------------------------
# 2. Test Feed-Forward Network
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

    # Model dimensions
    d_model = X.shape[-1]
    d_ff = 4 * d_model

    # Create Feed-Forward Network
    model = FeedForward(d_model, d_ff)

    # Forward pass
    output = model(X)

    print("Input shape:", X.shape)
    print("Hidden dimension:", d_ff)
    print("Output shape:", output.shape)

    print("\nFeed-Forward Network completed.")