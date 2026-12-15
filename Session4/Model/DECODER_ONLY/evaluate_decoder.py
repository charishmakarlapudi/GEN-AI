
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import DataLoader
from tokenizers import Tokenizer

from Model.DECODER_ONLY.decoder_model import DecoderOnlyTransformer
from Model.DECODER_ONLY.lm_head import LMHead
from Model.DECODER_ONLY.clm_dataset import CLMDataset, CLMCollator


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]

TOKENIZER_FILE = (
    PROJECT_DIR / "MODEL" / "TOKENIZATION" / "output" / "bpe_tokenizer.json"
)

VALIDATION_FILE = (
    PROJECT_DIR / "MODEL" / "TOKENIZATION" / "output" / "validation_tokenized_data.jsonl"
)

CHECKPOINT_FILE = (
    PROJECT_DIR / "MODEL" / "DECODER_ONLY" / "checkpoints" / "best_decoder_clm.pt"
)


# --------------------------------------------------
# 2. Device configuration
# --------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)


# --------------------------------------------------
# 3. Load tokenizer
# --------------------------------------------------

tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))

pad_id = tokenizer.token_to_id("[PAD]")


# --------------------------------------------------
# 4. Load validation dataset
# --------------------------------------------------

validation_dataset = CLMDataset(
    data_file=VALIDATION_FILE,
    tokenizer=tokenizer,
    max_seq_len=1179
)

collator = CLMCollator(pad_id=pad_id)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=2,
    shuffle=False,
    collate_fn=collator
)

print("Validation Stories:", len(validation_dataset))


# --------------------------------------------------
# 5. Load trained model
# --------------------------------------------------

checkpoint = torch.load(
    CHECKPOINT_FILE,
    map_location=device,
    weights_only=False
)

config = checkpoint["config"]

decoder = DecoderOnlyTransformer(
    vocab_size=config["vocab_size"],
    d_model=config["d_model"],
    num_heads=config["num_heads"],
    d_ff=config["d_ff"],
    num_layers=config["num_layers"],
    max_seq_len=config["max_seq_len"],
    dropout_rate=config["dropout_rate"]
).to(device)

lm_head = LMHead(
    d_model=config["d_model"],
    vocab_size=config["vocab_size"]
).to(device)

decoder.load_state_dict(checkpoint["decoder_state_dict"])
lm_head.load_state_dict(checkpoint["lm_head_state_dict"])

decoder.eval()
lm_head.eval()

print("Checkpoint Epoch:", checkpoint["epoch"])
print("Checkpoint Validation Loss:", checkpoint["validation_loss"])


# --------------------------------------------------
# 6. Evaluation
# --------------------------------------------------

criterion = nn.CrossEntropyLoss(
    ignore_index=-100,
    reduction="sum"
)

total_loss = 0.0
total_tokens = 0

top1_correct = 0
top5_correct = 0

with torch.no_grad():

    for batch in validation_loader:

        input_ids = batch["input_ids"].to(device)
        target_ids = batch["target_ids"].to(device)

        # Decoder forward pass
        decoder_output, _ = decoder(input_ids)

        # Vocabulary prediction
        logits = lm_head(decoder_output)

        # Calculate loss
        loss = criterion(
            logits.reshape(-1, config["vocab_size"]),
            target_ids.reshape(-1)
        )

        total_loss += loss.item()

        # Count valid target tokens
        valid_positions = target_ids != -100
        total_tokens += valid_positions.sum().item()

        # Top-1 prediction
        predictions = logits.argmax(dim=-1)

        top1_correct += (
            (predictions == target_ids) & valid_positions
        ).sum().item()

        # Top-5 predictions
        top5_predictions = logits.topk(5, dim=-1).indices

        top5_matches = (
            top5_predictions == target_ids.unsqueeze(-1)
        ).any(dim=-1)

        top5_correct += (
            top5_matches & valid_positions
        ).sum().item()


# --------------------------------------------------
# 7. Final metrics
# --------------------------------------------------

validation_loss = total_loss / total_tokens

top1_accuracy = (top1_correct / total_tokens) * 100

top5_accuracy = (top5_correct / total_tokens) * 100


# --------------------------------------------------
# 8. Display results
# --------------------------------------------------

print("\n========== DECODER-ONLY EVALUATION ==========")

print("Total Target Tokens:", total_tokens)

print(f"Validation Loss: {validation_loss:.4f}")

print(f"Top-1 Accuracy: {top1_accuracy:.2f}%")

print(f"Top-5 Accuracy: {top5_accuracy:.2f}%")

print("=============================================")
