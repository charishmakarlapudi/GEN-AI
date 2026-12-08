import torch
import torch.nn as nn


class MLMHead(nn.Module):
    """
    Masked Language Modeling head.

    Input:
        encoder_output: [batch_size, sequence_length, d_model]

    Output:
        logits: [batch_size, sequence_length, vocab_size]
    """

    def __init__(self, d_model, vocab_size):
        super().__init__()

        self.dense = nn.Linear(d_model, d_model)
        self.activation = nn.GELU()
        self.layer_norm = nn.LayerNorm(d_model)
        self.decoder = nn.Linear(d_model, vocab_size)

    def forward(self, encoder_output):
        x = self.dense(encoder_output)
        x = self.activation(x)
        x = self.layer_norm(x)
        logits = self.decoder(x)

        return logits


if __name__ == "__main__":
    # Standalone shape test
    d_model = 128
    vocab_size = 8000
    batch_size = 2
    sequence_length = 256

    mlm_head = MLMHead(d_model, vocab_size)

    sample_encoder_output = torch.randn(
        batch_size, sequence_length, d_model
    )

    logits = mlm_head(sample_encoder_output)

    print("Encoder Output Shape:", sample_encoder_output.shape)
    print("MLM Head Output Shape:", logits.shape)
    print("MLM Head Test Completed Successfully!")
