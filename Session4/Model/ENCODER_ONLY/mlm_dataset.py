
import json
import random
import torch

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer


# --------------------------------------------------
# 1. MLM Dataset
# --------------------------------------------------

class MLMDataset(Dataset):

    def __init__(
        self,
        data_file,
        tokenizer,
        max_seq_len=1177,
        mask_probability=0.15
    ):

        self.max_seq_len = max_seq_len
        self.mask_probability = mask_probability

        # Retrieve special token IDs
        self.pad_id = tokenizer.token_to_id("[PAD]")
        self.unk_id = tokenizer.token_to_id("[UNK]")
        self.bos_id = tokenizer.token_to_id("[BOS]")
        self.eos_id = tokenizer.token_to_id("[EOS]")
        self.mask_id = tokenizer.token_to_id("[MASK]")

        # Identify special token IDs
        self.special_token_ids = {
            self.pad_id,
            self.unk_id,
            self.bos_id,
            self.eos_id,
            self.mask_id
        }

        # Vocabulary IDs available for random replacement
        vocab_size = tokenizer.get_vocab_size()

        self.regular_token_ids = [
            token_id
            for token_id in range(vocab_size)
            if token_id not in self.special_token_ids
        ]

        # Load precomputed BPE token IDs
        self.stories = []

        with open(data_file, "r", encoding="utf-8") as file:

            for line in file:

                if not line.strip():
                    continue

                record = json.loads(line)

                # Use existing token IDs from tokenization.py
                self.stories.append(record["token_ids"])

        print("Total pre-tokenized stories loaded:", len(self.stories))

    def __len__(self):

        return len(self.stories)

    # --------------------------------------------------
    # 2. Apply MLM Masking Strategy
    # --------------------------------------------------

    def __getitem__(self, index):

        # Retrieve precomputed BPE token IDs
        token_ids = self.stories[index]

      

        # Add BOS and EOS tokens
        token_ids = (
            [self.bos_id]
            + token_ids
            + [self.eos_id]
        )

        input_ids = token_ids.copy()

        # Initialize labels with -100
        labels = [-100] * len(token_ids)

        # Identify positions eligible for masking
        candidate_positions = [
            i
            for i, token_id in enumerate(token_ids)
            if token_id not in self.special_token_ids
        ]

        # Select approximately 15% of eligible tokens
        if candidate_positions:

            num_to_mask = max(
                1,
                round(
                    len(candidate_positions) * self.mask_probability
                )
            )

            num_to_mask = min(
                num_to_mask,
                len(candidate_positions)
            )

            masked_positions = random.sample(
                candidate_positions,
                num_to_mask
            )

            for position in masked_positions:

                original_token = token_ids[position]

                # Store original token as prediction target
                labels[position] = original_token

                probability = random.random()

                # 80%: Replace with [MASK]
                if probability < 0.80:

                    input_ids[position] = self.mask_id

                # 10%: Replace with random vocabulary token
                elif probability < 0.90:

                    input_ids[position] = random.choice(
                        self.regular_token_ids
                    )

                # 10%: Keep original token unchanged
                else:

                    input_ids[position] = original_token

        return {
            "input_ids": torch.tensor(
                input_ids,
                dtype=torch.long
            ),

            "labels": torch.tensor(
                labels,
                dtype=torch.long
            )
        }


# --------------------------------------------------
# 3. MLM Data Collator
# --------------------------------------------------

class MLMCollator:

    def __init__(self, pad_token_id):

        self.pad_token_id = pad_token_id

    def __call__(self, batch):

        # Find maximum sequence length in the batch
        max_len = max(
            len(item["input_ids"])
            for item in batch
        )

        batch_size = len(batch)

        # Initialize padded tensors
        input_ids = torch.full(
            (batch_size, max_len),
            self.pad_token_id,
            dtype=torch.long
        )

        labels = torch.full(
            (batch_size, max_len),
            -100,
            dtype=torch.long
        )

        attention_mask = torch.zeros(
            (batch_size, max_len),
            dtype=torch.long
        )

        # Copy individual sequences into batch tensors
        for i, item in enumerate(batch):

            seq_len = len(item["input_ids"])

            input_ids[i, :seq_len] = item["input_ids"]

            labels[i, :seq_len] = item["labels"]

            attention_mask[i, :seq_len] = 1

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask
        }


# --------------------------------------------------
# 4. Test MLM Dataset
# --------------------------------------------------

if __name__ == "__main__":

    # Locate MODEL directory
    MODEL_DIR = Path(__file__).resolve().parents[1]

    # Locate trained BPE tokenizer
    TOKENIZER_FILE = (
        MODEL_DIR
        / "TOKENIZATION"
        / "output"
        / "bpe_tokenizer.json"
    )

    # Locate pre-tokenized data
    TOKENIZED_FILE = (
        MODEL_DIR
        / "TOKENIZATION"
        / "output"
        / "tokenized_data.jsonl"
    )

    # Load BPE tokenizer
    tokenizer = Tokenizer.from_file(
        str(TOKENIZER_FILE)
    )

    print("Vocabulary Size:", tokenizer.get_vocab_size())

    # Create MLM Dataset
    dataset = MLMDataset(
        data_file=TOKENIZED_FILE,
        tokenizer=tokenizer,
        max_seq_len=256,
        mask_probability=0.15
    )

    # Create DataLoader
    collator = MLMCollator(
        pad_token_id=tokenizer.token_to_id("[PAD]")
    )

    dataloader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=True,
        collate_fn=collator
    )

    # Get one batch
    batch = next(iter(dataloader))

    input_ids = batch["input_ids"]
    labels = batch["labels"]
    attention_mask = batch["attention_mask"]

    # Count selected masked positions
    masked_positions = (labels != -100)

    print("\n----- MLM DATASET TEST -----")

    print("Input IDs Shape:", input_ids.shape)
    print("Labels Shape:", labels.shape)
    print("Attention Mask Shape:", attention_mask.shape)

    print(
        "Number of Selected Mask Positions:",
        masked_positions.sum().item()
    )

    # Display one example after masking
    print("\nInput Tokens After Masking:")

    print(
        tokenizer.decode(
            input_ids[0].tolist(),
            skip_special_tokens=False
        )
    )

    # Display original target tokens at selected positions
    print("\nTarget Tokens at Selected Positions:")

    target_ids = labels[0][labels[0] != -100].tolist()

    print(
        tokenizer.decode(
            target_ids,
            skip_special_tokens=False
        )
    )

    print("\nMLM Dataset Test Completed Successfully!")
