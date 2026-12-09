import json
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from tokenizers import Tokenizer

from Model.ENCODER_ONLY.encoder_model import EncoderOnlyTransformer
from Model.ENCODER_ONLY.mlm_head import MLMHead
from Model.ENCODER_ONLY.mlm_dataset import MLMDataset, MLMCollator


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]

TOKENIZER_FILE = (
    PROJECT_DIR / "Model" / "TOKENIZATION" /
    "output" / "bpe_tokenizer.json"
)

TRAIN_FILE = (
    PROJECT_DIR / "Model" / "TOKENIZATION" /
    "output" / "tokenized_data.jsonl"
)

VALIDATION_RAW_FILE = (
    PROJECT_DIR / "Model" / "Data" / "validation.jsonl"
)

VALIDATION_TOKENIZED_FILE = (
    PROJECT_DIR / "Model" / "TOKENIZATION" /
    "output" / "validation_tokenized_data.jsonl"
)

CHECKPOINT_DIR = (
    PROJECT_DIR / "Model" / "ENCODER_ONLY" / "checkpoints"
)

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. TRAINING CONFIGURATION
# --------------------------------------------------

MAX_SEQ_LEN = 1179

MAX_TRAIN_STORIES = 44900
MAX_VALIDATION_STORIES = 100

BATCH_SIZE = 2
EPOCHS = 3
LEARNING_RATE = 0.0001

D_MODEL = 128
NUM_HEADS = 4
D_FF = 512
NUM_LAYERS = 2
DROPOUT_RATE = 0.1

MASK_PROBABILITY = 0.15

random.seed(42)
torch.manual_seed(42)


# --------------------------------------------------
# 3. DEVICE CONFIGURATION
# --------------------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training Device:", device)


# --------------------------------------------------
# 4. LOAD TOKENIZER
# --------------------------------------------------

tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))

vocab_size = tokenizer.get_vocab_size()

pad_token_id = tokenizer.token_to_id("[PAD]")

print("Vocabulary Size:", vocab_size)
print("Maximum Sequence Length:", MAX_SEQ_LEN)


# --------------------------------------------------
# 5. CREATE TOKENIZED VALIDATION DATA
# --------------------------------------------------

def create_validation_data():

    with open(
        VALIDATION_RAW_FILE,
        "r",
        encoding="utf-8"
    ) as input_file, open(
        VALIDATION_TOKENIZED_FILE,
        "w",
        encoding="utf-8"
    ) as output_file:

        for line in input_file:

            if line.strip():

                record = json.loads(line)
                story = record["text"]

                if story.strip():

                    encoding = tokenizer.encode(story)

                    tokenized_record = {
                        "tokens": encoding.tokens,
                        "token_ids": encoding.ids
                    }

                    output_file.write(
                        json.dumps(
                            tokenized_record,
                            ensure_ascii=False
                        ) + "\n"
                    )

    print("Validation data tokenized successfully!")


create_validation_data()


# --------------------------------------------------
# 6. LOAD TRAINING AND VALIDATION DATASETS
# --------------------------------------------------

train_dataset = MLMDataset(
    data_file=str(TRAIN_FILE),
    tokenizer=tokenizer,
    max_seq_len=MAX_SEQ_LEN,
    mask_probability=MASK_PROBABILITY
)

validation_dataset = MLMDataset(
    data_file=str(VALIDATION_TOKENIZED_FILE),
    tokenizer=tokenizer,
    max_seq_len=MAX_SEQ_LEN,
    mask_probability=MASK_PROBABILITY
)

# Select a smaller dataset for faster CPU training

train_indices = random.sample(
    range(len(train_dataset)),
    min(MAX_TRAIN_STORIES, len(train_dataset))
)

validation_indices = list(
    range(
        min(
            MAX_VALIDATION_STORIES,
            len(validation_dataset)
        )
    )
)

train_dataset = Subset(
    train_dataset,
    train_indices
)

validation_dataset = Subset(
    validation_dataset,
    validation_indices
)

print("Training Stories:", len(train_dataset))
print("Validation Stories:", len(validation_dataset))


# --------------------------------------------------
# 7. DATA LOADERS
# --------------------------------------------------

collator = MLMCollator(
    pad_token_id=pad_token_id
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collator,
    num_workers=0
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collator,
    num_workers=0
)


# --------------------------------------------------
# 8. INITIALIZE ENCODER AND MLM HEAD
# --------------------------------------------------

encoder = EncoderOnlyTransformer(
    vocab_size=vocab_size,
    d_model=D_MODEL,
    num_heads=NUM_HEADS,
    d_ff=D_FF,
    num_layers=NUM_LAYERS,
    max_seq_len=MAX_SEQ_LEN,
    dropout_rate=DROPOUT_RATE
).to(device)

mlm_head = MLMHead(
    d_model=D_MODEL,
    vocab_size=vocab_size
).to(device)


# --------------------------------------------------
# 9. LOSS FUNCTION AND OPTIMIZER
# --------------------------------------------------

criterion = nn.CrossEntropyLoss(
    ignore_index=-100,
    reduction="sum"
)

optimizer = torch.optim.AdamW(
    list(encoder.parameters()) +
    list(mlm_head.parameters()),
    lr=LEARNING_RATE
)


# --------------------------------------------------
# 10. VALIDATION FUNCTION
# --------------------------------------------------

def validate():

    encoder.eval()
    mlm_head.eval()

    random.seed(42)
    torch.manual_seed(42)

    total_loss = 0.0
    total_masked_tokens = 0

    with torch.no_grad():

        for batch in validation_loader:

            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            encoder_output, _ = encoder(
                input_ids,
                attention_mask
            )

            logits = mlm_head(encoder_output)

            loss = criterion(
                logits.reshape(-1, vocab_size),
                labels.reshape(-1)
            )

            masked_count = (labels != -100).sum().item()

            total_loss += loss.item()
            total_masked_tokens += masked_count

    if total_masked_tokens == 0:
        raise RuntimeError("No masked tokens found in validation data.")

    return total_loss / total_masked_tokens


# --------------------------------------------------
# 11. CHECKPOINT SAVING FUNCTION
# --------------------------------------------------

def save_checkpoint(filename, epoch, validation_loss):

    checkpoint_path = CHECKPOINT_DIR / filename

    torch.save(
        {
            "epoch": epoch,
            "encoder_state_dict": encoder.state_dict(),
            "mlm_head_state_dict": mlm_head.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "validation_loss": validation_loss,
            "config": {
                "vocab_size": vocab_size,
                "max_seq_len": MAX_SEQ_LEN,
                "d_model": D_MODEL,
                "num_heads": NUM_HEADS,
                "d_ff": D_FF,
                "num_layers": NUM_LAYERS,
                "dropout_rate": DROPOUT_RATE,
                "max_validation_stories": MAX_VALIDATION_STORIES
            }
        },
        checkpoint_path
    )

    print("Checkpoint saved:", checkpoint_path)


# --------------------------------------------------
# 12. TRAINING LOOP
# --------------------------------------------------

best_validation_loss = float("inf")

try:

    for epoch in range(EPOCHS):

        encoder.train()
        mlm_head.train()

        total_loss = 0.0
        total_masked_tokens = 0

        print(f"\nStarting Epoch {epoch + 1}/{EPOCHS}")

        for step, batch in enumerate(train_loader):

            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            optimizer.zero_grad()

            # Encoder forward pass

            encoder_output, _ = encoder(
                input_ids,
                attention_mask
            )

            # MLM Head forward pass

            logits = mlm_head(encoder_output)

            # Calculate loss only at masked positions

            loss = criterion(
                logits.reshape(-1, vocab_size),
                labels.reshape(-1)
            )

            masked_count = (labels != -100).sum().item()

            if masked_count == 0:
                continue

            normalized_loss = loss / masked_count

            # Backpropagation

            normalized_loss.backward()

            # Update model parameters

            optimizer.step()

            total_loss += loss.item()
            total_masked_tokens += masked_count

            # Display progress every 10 steps

            if (step + 1) % 10 == 0:

                print(
                    f"Epoch {epoch + 1} | "
                    f"Step {step + 1}/{len(train_loader)} | "
                    f"Loss: {normalized_loss.item():.4f}"
                )

            # Save backup checkpoint every 100 steps

            if (step + 1) % 100 == 0:

                save_checkpoint(
                    "latest_encoder_mlm.pt",
                    epoch + 1,
                    None
                )

        train_loss = (
            total_loss / max(total_masked_tokens, 1)
        )

        print("\nRunning validation...")

        validation_loss = validate()

        print(f"\nEpoch {epoch + 1} Results")
        print(f"Training Loss: {train_loss:.4f}")
        print(f"Validation Loss: {validation_loss:.4f}")

        # Save best checkpoint

        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss

            save_checkpoint(
                "best_encoder_mlm.pt",
                epoch + 1,
                validation_loss
            )

except KeyboardInterrupt:

    print("\nTraining interrupted.")

    save_checkpoint(
        "interrupted_encoder_mlm.pt",
        epoch + 1,
        None
    )

    print("Partial model weights have been saved.")

    raise SystemExit(0)


print("\nEncoder MLM Training Completed!")
print("Best Validation Loss:", best_validation_loss)