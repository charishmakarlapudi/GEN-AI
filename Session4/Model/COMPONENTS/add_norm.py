
import torch
import torch.nn as nn
from pathlib import Path


# --------------------------------------------------
# Residual Connection and Layer Normalization
# --------------------------------------------------

class AddNorm(nn.Module):

    def __init__(self, d_model):

        super().__init__()

        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, X, sublayer_output):

        # Residual connection
        residual_output = X + sublayer_output

        # Layer normalization
        output = self.layer_norm(residual_output)

        return output


# --------------------------------------------------
# Test AddNorm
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

    d_model = X.shape[-1]

    # Create a sample sublayer output for testing
    sublayer_output = torch.randn_like(X)

    # Create AddNorm module
    add_norm = AddNorm(d_model)

    # Forward pass
    output = add_norm(X, sublayer_output)

    print("Input shape:", X.shape)
    print("Sublayer output shape:", sublayer_output.shape)
    print("Final output shape:", output.shape)

    print("\nResidual Connection and Layer Normalization completed.")
