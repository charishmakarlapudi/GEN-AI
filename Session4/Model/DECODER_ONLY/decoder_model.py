
import torch
import torch.nn as nn

from Model.DECODER_ONLY.decoder_block import DecoderBlock


class DecoderOnlyTransformer(nn.Module):

    def __init__(
        self,
        vocab_size,
        d_model=128,
        num_heads=4,
        d_ff=512,
        num_layers=2,
        max_seq_len=1179,
        dropout_rate=0.1
    ):

        super().__init__()

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len

        # 1. Token Embedding
        self.token_embedding = nn.Embedding(
            vocab_size,
            d_model
        )

        # 2. Positional Embedding
        self.position_embedding = nn.Embedding(
            max_seq_len,
            d_model
        )

        # 3. Embedding Dropout
        self.embedding_dropout = nn.Dropout(
            dropout_rate
        )

        # 4. Stack of Decoder Blocks
        self.decoder_blocks = nn.ModuleList([
            DecoderBlock(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                dropout_rate=dropout_rate
            )
            for _ in range(num_layers)
        ])

    def forward(self, input_ids):

        batch_size, seq_len = input_ids.shape

        # Check maximum sequence length
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds "
                f"maximum length {self.max_seq_len}"
            )

        # 5. Create Position IDs
        position_ids = torch.arange(
            seq_len,
            device=input_ids.device
        ).unsqueeze(0)

        # 6. Token Embeddings
        token_embeddings = self.token_embedding(input_ids)

        # 7. Position Embeddings
        position_embeddings = self.position_embedding(
            position_ids
        )

        # 8. Combine Token and Position Embeddings
        x = token_embeddings + position_embeddings

        x = self.embedding_dropout(x)

        # 9. Pass through Decoder Blocks
        all_attention_weights = []

        for decoder_block in self.decoder_blocks:

            x, attention_weights = decoder_block(x)

            all_attention_weights.append(attention_weights)

        # 10. Return Final Representations
        return x, all_attention_weights


# --------------------------------------------------
# TEST THE DECODER MODEL
# --------------------------------------------------

if __name__ == "__main__":

    vocab_size = 8000

    model = DecoderOnlyTransformer(
        vocab_size=vocab_size,
        d_model=128,
        num_heads=4,
        d_ff=512,
        num_layers=2,
        max_seq_len=1179,
        dropout_rate=0.1
    )

    # Batch size = 2, Sequence length = 10
    input_ids = torch.randint(
        0,
        vocab_size,
        (2, 10)
    )

    output, attention_weights = model(input_ids)

    print("Input Shape:", input_ids.shape)
    print("Decoder Output Shape:", output.shape)

    for i, weights in enumerate(attention_weights):

        print(
            f"Decoder Block {i+1} Attention Shape:",
            weights.shape
        )

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    print("Total Parameters:", total_parameters)
