import torch
from pathlib import Path
from tokenizers import Tokenizer

from Model.ENCODER_ONLY.encoder_model import EncoderOnlyTransformer
from Model.ENCODER_ONLY.mlm_head import MLMHead


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]

TOKENIZER_FILE = (
    PROJECT_DIR
    / "Model"
    / "TOKENIZATION"
    / "output"
    / "bpe_tokenizer.json"
)

CHECKPOINT_DIR = (
    PROJECT_DIR
    / "Model"
    / "ENCODER_ONLY"
    / "checkpoints"
)

CHECKPOINT_FILE = CHECKPOINT_DIR / "best_encoder_mlm.pt"


# --------------------------------------------------
# 2. SELECT DEVICE
# --------------------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# --------------------------------------------------
# 3. LOAD TOKENIZER
# --------------------------------------------------

tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))

vocab_size = tokenizer.get_vocab_size()

PAD_ID = tokenizer.token_to_id("[PAD]")
UNK_ID = tokenizer.token_to_id("[UNK]")
BOS_ID = tokenizer.token_to_id("[BOS]")
EOS_ID = tokenizer.token_to_id("[EOS]")
MASK_ID = tokenizer.token_to_id("[MASK]")

special_token_ids = {
    PAD_ID,
    UNK_ID,
    BOS_ID,
    EOS_ID,
    MASK_ID
}

if None in special_token_ids:
    raise ValueError("Required special tokens are missing.")

print("Tokenizer loaded.")
print("Vocabulary size:", vocab_size)


# --------------------------------------------------
# 4. LOAD TRAINED CHECKPOINT
# --------------------------------------------------

if not CHECKPOINT_FILE.exists():

    backup_files = [
        CHECKPOINT_DIR / "latest_encoder_mlm.pt",
        CHECKPOINT_DIR / "interrupted_encoder_mlm.pt"
    ]

    available_backups = [
        path for path in backup_files if path.exists()
    ]

    if available_backups:

        CHECKPOINT_FILE = max(
            available_backups,
            key=lambda path: path.stat().st_mtime
        )

        print("Warning: Using a partially trained model.")

    else:

        raise FileNotFoundError(
            "No model checkpoint found. "
            "Run train_encoder.py first."
        )

print("Loading checkpoint:", CHECKPOINT_FILE)

checkpoint = torch.load(
    CHECKPOINT_FILE,
    map_location=device,
    weights_only=False
)

config = checkpoint["config"]

encoder_state = checkpoint["encoder_state_dict"]
mlm_state = checkpoint["mlm_head_state_dict"]

if config["vocab_size"] != vocab_size:
    raise ValueError("Tokenizer and checkpoint vocabulary sizes differ.")


# --------------------------------------------------
# 5. INITIALIZE ENCODER MODEL
# --------------------------------------------------

encoder = EncoderOnlyTransformer(
    vocab_size=config["vocab_size"],
    d_model=config["d_model"],
    num_heads=config["num_heads"],
    d_ff=config["d_ff"],
    num_layers=config["num_layers"],
    max_seq_len=config["max_seq_len"],
    dropout_rate=config["dropout_rate"]
).to(device)


# --------------------------------------------------
# 6. INITIALIZE MLM HEAD
# --------------------------------------------------

mlm_head = MLMHead(
    d_model=config["d_model"],
    vocab_size=config["vocab_size"]
).to(device)


# --------------------------------------------------
# 7. LOAD TRAINED WEIGHTS
# --------------------------------------------------

encoder.load_state_dict(encoder_state)
mlm_head.load_state_dict(mlm_state)

encoder.eval()
mlm_head.eval()

print("Trained Encoder loaded successfully.")
print("Trained MLM Head loaded successfully.")
print("Maximum Sequence Length:", config["max_seq_len"])


# --------------------------------------------------
# 8. PREDICT MASKED WORDS
# --------------------------------------------------

def predict_masked_words(sentence, top_k=5):

    if sentence.count("[MASK]") != 1:

        raise ValueError(
            "Please provide exactly one [MASK] token."
        )

    # Split sentence around MASK

    parts = sentence.split("[MASK]")

    left_text = parts[0]
    right_text = parts[1]

    # Tokenize left and right parts

    left_encoding = tokenizer.encode(
        left_text,
        add_special_tokens=False
    )

    right_encoding = tokenizer.encode(
        right_text,
        add_special_tokens=False
    )

    left_ids = left_encoding.ids
    right_ids = right_encoding.ids

    # Construct input sequence

    input_ids = (
        [BOS_ID]
        + left_ids
        + [MASK_ID]
        + right_ids
        + [EOS_ID]
    )

    mask_position = len(left_ids) + 1

    if len(input_ids) > config["max_seq_len"]:

        raise ValueError(
            "Input sentence exceeds maximum sequence length."
        )

    print("\nTokenization details:")
    print("Left tokens:", left_encoding.tokens)
    print("Right tokens:", right_encoding.tokens)
    print("Input IDs:", input_ids)
    print("MASK ID:", MASK_ID)
    print("MASK position:", mask_position)

    # Convert input to tensor

    input_tensor = torch.tensor(
        [input_ids],
        dtype=torch.long
    ).to(device)

    # Model inference

    with torch.no_grad():

        encoder_output, attention_weights = encoder(
            input_tensor
        )

        logits = mlm_head(encoder_output)

        mask_logits = logits[0, mask_position].clone()

        # Exclude special tokens

        for token_id in special_token_ids:

            mask_logits[token_id] = float("-inf")

        probabilities = torch.softmax(
            mask_logits,
            dim=-1
        )

        top_k = min(
            top_k,
            vocab_size - len(special_token_ids)
        )

        top_probabilities, top_token_ids = torch.topk(
            probabilities,
            top_k
        )

    # Display predictions

    print("\nInput sentence:")
    print(sentence)

    print("\nTop predictions:")

    for rank, (token_id, probability) in enumerate(
        zip(
            top_token_ids.tolist(),
            top_probabilities.tolist()
        ),
        start=1
    ):

        predicted_token = tokenizer.decode([token_id])

        print(
            f"{rank}. {predicted_token} "
            f"(Probability: {probability:.4f})"
        )


# --------------------------------------------------
# 9. TEST THE TRAINED MODEL
# --------------------------------------------------

if __name__ == "__main__":

    print("\n========== MASKED WORD PREDICTION ==========")
    print("Enter a sentence containing one [MASK] token.")
    print("Type exit to stop.")

    while True:

        sentence = input("\nEnter sentence: ").strip()

        if sentence.lower() == "exit":

            print("Program terminated.")
            break

        if not sentence:
            continue

        try:

            predict_masked_words(
                sentence,
                top_k=5
            )

        except ValueError as error:

            print("Error:", error)