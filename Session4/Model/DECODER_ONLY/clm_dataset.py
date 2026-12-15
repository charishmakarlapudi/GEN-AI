
import json
import torch
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer


class CLMDataset(Dataset):

    def __init__(self, data_file, tokenizer, max_seq_len=1179):

        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

        # Special token IDs
        self.pad_id = tokenizer.token_to_id("[PAD]")
        self.bos_id = tokenizer.token_to_id("[BOS]")
        self.eos_id = tokenizer.token_to_id("[EOS]")

        self.stories = []

        # Load tokenized stories
        with open(data_file, "r", encoding="utf-8") as f:

            for line in f:

                record = json.loads(line)

                token_ids = record["token_ids"]

                self.stories.append(token_ids)

    def __len__(self):

        return len(self.stories)

    def __getitem__(self, idx):

        token_ids = self.stories[idx]

        # Add BOS and EOS tokens
        token_ids = (
            [self.bos_id]
            + token_ids
            + [self.eos_id]
        )

        # Create input and target sequences
        input_ids = token_ids[:-1]
        target_ids = token_ids[1:]

        return {
            "input_ids": torch.tensor(
                input_ids,
                dtype=torch.long
            ),
            "target_ids": torch.tensor(
                target_ids,
                dtype=torch.long
            )
        }


class CLMCollator:

    def __init__(self, pad_id):

        self.pad_id = pad_id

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
            self.pad_id,
            dtype=torch.long
        )

        target_ids = torch.full(
            (batch_size, max_len),
            -100,
            dtype=torch.long
        )

        attention_mask = torch.zeros(
            batch_size,
            max_len,
            dtype=torch.long
        )

        # Copy sequences into batch tensors
        for i, item in enumerate(batch):

            seq_len = len(item["input_ids"])

            input_ids[i, :seq_len] = item["input_ids"]

            target_ids[i, :seq_len] = item["target_ids"]

            attention_mask[i, :seq_len] = 1

        return {
            "input_ids": input_ids,
            "target_ids": target_ids,
            "attention_mask": attention_mask
        }


# --------------------------------------------------
# TEST THE CLM DATASET
# --------------------------------------------------

if __name__ == "__main__":

    PROJECT_DIR = Path(__file__).resolve().parents[2]

    TOKENIZER_FILE = (
        PROJECT_DIR
        / "MODEL"
        / "TOKENIZATION"
        / "output"
        / "bpe_tokenizer.json"
    )

    DATA_FILE = (
        PROJECT_DIR
        / "MODEL"
        / "TOKENIZATION"
        / "output"
        / "tokenized_data.jsonl"
    )

    # Load existing BPE tokenizer
    tokenizer = Tokenizer.from_file(
        str(TOKENIZER_FILE)
    )

    # Create dataset
    dataset = CLMDataset(
        data_file=DATA_FILE,
        tokenizer=tokenizer,
        max_seq_len=1179
    )

    # Create collator
    collator = CLMCollator(
        pad_id=tokenizer.token_to_id("[PAD]")
    )

    # Create DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        collate_fn=collator
    )

    # Get one batch
    batch = next(iter(dataloader))

    print("Total Stories:", len(dataset))

    print(
        "Input IDs Shape:",
        batch["input_ids"].shape
    )

    print(
        "Target IDs Shape:",
        batch["target_ids"].shape
    )

    print(
        "Attention Mask Shape:",
        batch["attention_mask"].shape
    )

    print("\nFirst Input Sequence:")
    print(batch["input_ids"][0])

    print("\nFirst Target Sequence:")
    print(batch["target_ids"][0])

    print("\nInput Tokens:")
    print(
        tokenizer.decode(
            batch["input_ids"][0].tolist()
        )
    )

    print("\nTarget Tokens:")
    print(
        tokenizer.decode(
            batch["target_ids"][0].tolist()
        )
    )
