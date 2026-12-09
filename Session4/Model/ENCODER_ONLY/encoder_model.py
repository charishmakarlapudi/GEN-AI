
import json
import torch
import torch.nn as nn
from pathlib import Path
from tokenizers import Tokenizer

# Import Transformer Encoder Block
from Model.COMPONENTS.encoder_block import TransformerEncoderBlock


# --------------------------------------------------
# 1. Encoder-Only Transformer Model
# --------------------------------------------------

class EncoderOnlyTransformer(nn.Module):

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

        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.num_layers = num_layers

        # 1. Trainable Token Embedding
        self.token_embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model
        )

        # 2. Trainable Positional Embedding
        self.position_embedding = nn.Embedding(
            num_embeddings=max_seq_len,
            embedding_dim=d_model
        )

        self.embedding_dropout = nn.Dropout(dropout_rate)

        # 3. Stack of Transformer Encoder Blocks
        self.encoder_blocks = nn.ModuleList([
            TransformerEncoderBlock(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                dropout_rate=dropout_rate
            )
            for _ in range(num_layers)
        ])

    def forward(self, input_ids, padding_mask=None):

        # Input shape: (batch_size, sequence_length)
        batch_size, seq_len = input_ids.shape

        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds "
                f"max_seq_len {self.max_seq_len}"
            )

        # 4. Generate Position Indices
        position_ids = torch.arange(
            seq_len,
            device=input_ids.device
        ).unsqueeze(0).expand(batch_size, seq_len)

        # 5. Generate Token Embeddings
        token_embeddings = self.token_embedding(input_ids)

        # 6. Generate Positional Embeddings
        position_embeddings = self.position_embedding(position_ids)

        # 7. Combine Token and Positional Embeddings
        X = token_embeddings + position_embeddings

        X = self.embedding_dropout(X)

        # 8. Create Padding Mask if Not Provided
        if padding_mask is None:
            padding_mask = torch.ones_like(input_ids)

        # 9. Pass Input Through Encoder Blocks
        all_attention_weights = []

        for encoder_block in self.encoder_blocks:

            X, attention_weights = encoder_block(
                X,
                padding_mask
            )

            all_attention_weights.append(attention_weights)

        # 10. Return Final Contextualized Representations
        return X, all_attention_weights


# --------------------------------------------------
# 2. Load Actual TinyStories for Testing
# --------------------------------------------------

def extract_story(record):

    # Handle JSON records containing story text
    if isinstance(record, dict):

        possible_keys = [
            "text",
            "story",
            "content",
            "story_text"
        ]

        for key in possible_keys:
            if key in record and isinstance(record[key], str):
                return record[key]

        raise ValueError(
            "Could not find story text in the JSON record. "
            "Check the keys in train.jsonl."
        )

    # Handle records stored directly as strings
    if isinstance(record, str):
        return record

    raise ValueError("Unsupported story record format.")


def load_test_stories(data_file, number_of_stories=2):

    stories = []

    with open(data_file, "r", encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                record = line.strip()

            story = extract_story(record)

            if story.strip():
                stories.append(story)

            if len(stories) == number_of_stories:
                break

    if len(stories) < number_of_stories:
        raise ValueError(
            f"Only {len(stories)} valid stories found in the dataset."
        )

    return stories


# --------------------------------------------------
# 3. Convert Stories into Padded Token IDs
# --------------------------------------------------

def prepare_input_ids(
    stories,
    tokenizer,
    max_seq_len
):

    pad_id = tokenizer.token_to_id("[PAD]")
    bos_id = tokenizer.token_to_id("[BOS]")
    eos_id = tokenizer.token_to_id("[EOS]")

    if None in (pad_id, bos_id, eos_id):
        raise ValueError(
            "Tokenizer must contain [PAD], [BOS] and [EOS] tokens."
        )

    encoded_stories = []

    for story in stories:

        # Tokenize actual story text
        token_ids = tokenizer.encode(story).ids

        # Reserve two positions for BOS and EOS
        token_ids = token_ids[:max_seq_len - 2]

        # Add BOS and EOS tokens
        token_ids = [bos_id] + token_ids + [eos_id]

        encoded_stories.append(token_ids)

    # Find maximum length in this batch
    batch_max_len = max(
        len(ids) for ids in encoded_stories
    )

    # Create padded input tensor
    input_ids = torch.full(
        (len(encoded_stories), batch_max_len),
        pad_id,
        dtype=torch.long
    )

    for i, ids in enumerate(encoded_stories):

        input_ids[i, :len(ids)] = torch.tensor(
            ids,
            dtype=torch.long
        )

    # 1 = valid token, 0 = padding token
    padding_mask = (input_ids != pad_id).long()

    return input_ids, padding_mask


# --------------------------------------------------
# 4. Test the Encoder-Only Model with TinyStories
# --------------------------------------------------

if __name__ == "__main__":

    # Locate MODEL directory
    MODEL_DIR = Path(__file__).resolve().parents[1]

    # Locate tokenizer
    TOKENIZER_FILE = (
        MODEL_DIR / "TOKENIZATION" / "output" / "bpe_tokenizer.json"
    )

    # Locate training dataset
    TRAIN_FILE = (
        MODEL_DIR / "DATA" / "train.jsonl"
    )

    # Load BPE tokenizer
    tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))

    vocab_size = tokenizer.get_vocab_size()

    print("Vocabulary Size:", vocab_size)

    # Load two actual TinyStories
    stories = load_test_stories(
        TRAIN_FILE,
        number_of_stories=2
    )

    print("\nNumber of stories loaded:", len(stories))

    for i, story in enumerate(stories):
        print(f"\nStory {i + 1}:")
        print(story[:200])

    # Prepare token IDs and padding mask
    max_seq_len = 256

    input_ids, padding_mask = prepare_input_ids(
        stories,
        tokenizer,
        max_seq_len
    )

    # Create Encoder-Only Model
    model = EncoderOnlyTransformer(
        vocab_size=vocab_size,
        d_model=128,
        num_heads=4,
        d_ff=512,
        num_layers=2,
        max_seq_len=max_seq_len,
        dropout_rate=0.1
    )

    # Evaluation mode disables dropout
    model.eval()

    # Forward Pass
    with torch.no_grad():

        output, attention_weights = model(
            input_ids,
            padding_mask
        )

    # Display Results
    print("\n----- ENCODER MODEL TEST -----")

    print("Input IDs Shape:", input_ids.shape)

    print("Padding Mask Shape:", padding_mask.shape)

    print("Encoder Output Shape:", output.shape)

    print(
        "Number of Encoder Blocks:",
        len(attention_weights)
    )

    print(
        "Attention Weights Shape:",
        attention_weights[0].shape
    )

    print(
        "Total Trainable Parameters:",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )
    )

    print("\nEncoder Model Test Completed Successfully!")
