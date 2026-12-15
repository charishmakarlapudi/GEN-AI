
import json
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import DataLoader
from tokenizers import Tokenizer

from Model.DECODER_ONLY.decoder_model import DecoderOnlyTransformer
from Model.DECODER_ONLY.lm_head import LMHead
from Model.DECODER_ONLY.clm_dataset import CLMDataset, CLMCollator


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]

TOKENIZER_FILE = (
    PROJECT_DIR / "MODEL" / "TOKENIZATION" /
    "output" / "bpe_tokenizer.json"
)

TRAIN_FILE = (
    PROJECT_DIR / "MODEL" / "TOKENIZATION" /
    "output" / "tokenized_data.jsonl"
)

VALIDATION_RAW_FILE = (
    PROJECT_DIR / "MODEL" / "DATA" / "validation.jsonl"
)

VALIDATION_TOKENIZED_FILE = (
    PROJECT_DIR / "MODEL" / "TOKENIZATION" /
    "output" / "validation_tokenized_data.jsonl"
)

CHECKPOINT_DIR = (
    PROJECT_DIR / "MODEL" / "DECODER_ONLY" / "checkpoints"
)

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

BEST_CHECKPOINT = CHECKPOINT_DIR / "best_decoder_clm.pt"


# --------------------------------------------------
# 2. TRAINING CONFIGURATION
# --------------------------------------------------

BATCH_SIZE = 2
EPOCHS = 1
LEARNING_RATE = 0.0001

D_MODEL = 128
NUM_HEADS = 4
D_FF = 512
NUM_LAYERS = 2
MAX_SEQ_LEN = 1179
DROPOUT_RATE = 0.1

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# --------------------------------------------------
# 3. LOAD TOKENIZER
# --------------------------------------------------

tokenizer = Tokenizer.from_file(
    str(TOKENIZER_FILE)
)

vocab_size = tokenizer.get_vocab_size()

PAD_ID = tokenizer.token_to_id("[PAD]")

print("Vocabulary Size:", vocab_size)


# --------------------------------------------------
# 4. CREATE VALIDATION TOKENIZED DATA
# --------------------------------------------------

def create_validation_data():

    if VALIDATION_TOKENIZED_FILE.exists():
        print("Validation tokenized file already exists.")
        return

    print("Creating validation tokenized data...")

    with open(
        VALIDATION_RAW_FILE,
        "r",
        encoding="utf-8"
    ) as infile, open(
        VALIDATION_TOKENIZED_FILE,
        "w",
        encoding="utf-8"
    ) as outfile:

        for line in infile:

            record = json.loads(line)

            text = record["text"]

            token_ids = tokenizer.encode(text).ids

            output_record = {
                "token_ids": token_ids
            }

            outfile.write(
                json.dumps(output_record) + "\n"
            )

    print("Validation tokenization completed.")


# --------------------------------------------------
# 5. CREATE DATASETS AND DATALOADERS
# --------------------------------------------------

create_validation_data()

train_dataset = CLMDataset(
    data_file=TRAIN_FILE,
    tokenizer=tokenizer,
    max_seq_len=MAX_SEQ_LEN
)

validation_dataset = CLMDataset(
    data_file=VALIDATION_TOKENIZED_FILE,
    tokenizer=tokenizer,
    max_seq_len=MAX_SEQ_LEN
)

collator = CLMCollator(
    pad_id=PAD_ID
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collator
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collator
)

print("Training Stories:", len(train_dataset))
print("Validation Stories:", len(validation_dataset))


# --------------------------------------------------
# 6. INITIALIZE DECODER MODEL
# --------------------------------------------------

decoder = DecoderOnlyTransformer(
    vocab_size=vocab_size,
    d_model=D_MODEL,
    num_heads=NUM_HEADS,
    d_ff=D_FF,
    num_layers=NUM_LAYERS,
    max_seq_len=MAX_SEQ_LEN,
    dropout_rate=DROPOUT_RATE
).to(device)


# --------------------------------------------------
# 7. INITIALIZE LM HEAD
# --------------------------------------------------

lm_head = LMHead(
    d_model=D_MODEL,
    vocab_size=vocab_size
).to(device)


# --------------------------------------------------
# 8. LOSS FUNCTION
# --------------------------------------------------

criterion = nn.CrossEntropyLoss(
    ignore_index=-100,
    reduction="sum"
)


# --------------------------------------------------
# 9. OPTIMIZER
# --------------------------------------------------

optimizer = torch.optim.AdamW(
    list(decoder.parameters()) +
    list(lm_head.parameters()),
    lr=LEARNING_RATE
)


# --------------------------------------------------
# 10. VALIDATION FUNCTION
# --------------------------------------------------

def validate():

    decoder.eval()
    lm_head.eval()

    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():

        for batch in validation_loader:

            input_ids = batch["input_ids"].to(device)

            target_ids = batch["target_ids"].to(device)

            # Decoder forward pass
            decoder_output, _ = decoder(input_ids)

            # LM Head
            logits = lm_head(decoder_output)

            # Calculate loss
            loss = criterion(
                logits.reshape(-1, vocab_size),
                target_ids.reshape(-1)
            )

            total_loss += loss.item()

            total_tokens += (
                target_ids != -100
            ).sum().item()

    average_loss = total_loss / total_tokens

    return average_loss


# --------------------------------------------------
# 11. TRAINING LOOP
# --------------------------------------------------

best_validation_loss = float("inf")

for epoch in range(EPOCHS):

    decoder.train()
    lm_head.train()

    total_train_loss = 0.0
    total_train_tokens = 0

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")

    for step, batch in enumerate(train_loader):

        input_ids = batch["input_ids"].to(device)

        target_ids = batch["target_ids"].to(device)

        # Clear previous gradients
        optimizer.zero_grad()

        # Decoder forward pass
        decoder_output, _ = decoder(input_ids)

        # LM Head
        logits = lm_head(decoder_output)

        # Calculate loss
        loss = criterion(
            logits.reshape(-1, vocab_size),
            target_ids.reshape(-1)
        )

        # Normalize loss by valid target tokens
        num_tokens = (
            target_ids != -100
        ).sum()

        normalized_loss = loss / num_tokens

        # Backpropagation
        normalized_loss.backward()

        # Update model parameters
        optimizer.step()

        total_train_loss += loss.item()

        total_train_tokens += num_tokens.item()

        if (step + 1) % 100 == 0:

            print(
                f"Step {step + 1}/{len(train_loader)} "
                f"Training Loss: "
                f"{total_train_loss / total_train_tokens:.4f}"
            )

    # Calculate average training loss
    train_loss = (
        total_train_loss / total_train_tokens
    )

    # Calculate validation loss
    validation_loss = validate()

    print(f"Training Loss: {train_loss:.4f}")
    print(f"Validation Loss: {validation_loss:.4f}")

    # Save best checkpoint
    if validation_loss < best_validation_loss:

        best_validation_loss = validation_loss

        torch.save(
            {
                "epoch": epoch + 1,
                "decoder_state_dict": decoder.state_dict(),
                "lm_head_state_dict": lm_head.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "validation_loss": validation_loss,
                "config": {
                    "vocab_size": vocab_size,
                    "d_model": D_MODEL,
                    "num_heads": NUM_HEADS,
                    "d_ff": D_FF,
                    "num_layers": NUM_LAYERS,
                    "max_seq_len": MAX_SEQ_LEN,
                    "dropout_rate": DROPOUT_RATE
                }
            },
            BEST_CHECKPOINT
        )

        print("Best checkpoint saved:", BEST_CHECKPOINT)


print("\nDecoder training completed.")
print("Best Validation Loss:", best_validation_loss)
