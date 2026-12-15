
import torch
import torch.nn as nn


class LMHead(nn.Module):

    def __init__(self, d_model, vocab_size):

        super().__init__()

        # Project hidden representation to vocabulary dimension
        self.decoder = nn.Linear(
            d_model,
            vocab_size
        )

    def forward(self, decoder_output):

        # Convert decoder representations into vocabulary logits
        logits = self.decoder(decoder_output)

        return logits
