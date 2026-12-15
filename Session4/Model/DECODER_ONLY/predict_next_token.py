
import torch
from pathlib import Path
from tokenizers import Tokenizer

from Model.DECODER_ONLY.decoder_model import DecoderOnlyTransformer
from Model.DECODER_ONLY.lm_head import LMHead

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]

TOKENIZER_FILE = (
    PROJECT_DIR / "MODEL" / "TOKENIZATION" / "output" / "bpe_tokenizer.json"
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

bos_id = tokenizer.token_to_id("[BOS]")
eos_id = tokenizer.token_to_id("[EOS]")

# --------------------------------------------------
# 4. Load trained model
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

print("Trained Decoder model loaded successfully.")

# --------------------------------------------------
# 5. Next-token prediction function
# --------------------------------------------------

def predict_next_token(prompt, top_k=5):

    # Tokenize prompt
    prompt_ids = tokenizer.encode(prompt).ids

    # Add BOS token
    input_ids = [bos_id] + prompt_ids

    if len(input_ids) > config["max_seq_len"]:
        raise ValueError("Prompt exceeds maximum sequence length.")

    input_tensor = torch.tensor(
        [input_ids],
        dtype=torch.long,
        device=device
    )

    # Model prediction
    with torch.no_grad():

        decoder_output, _ = decoder(input_tensor)

        logits = lm_head(decoder_output)

        # Select logits from the last position
        next_token_logits = logits[0, -1, :]

        # Convert logits into probabilities
        probabilities = torch.softmax(
            next_token_logits,
            dim=-1
        )

        # Get Top-K predictions
        top_probabilities, top_indices = torch.topk(
            probabilities,
            k=top_k
        )

    print("\nPrompt:", prompt)
    print("\nTop", top_k, "Next Token Predictions:")

    for i, (token_id, probability) in enumerate(
        zip(top_indices.tolist(), top_probabilities.tolist()),
        start=1
    ):

        token = tokenizer.id_to_token(token_id)

        decoded_token = tokenizer.decode([token_id])

        print(
            f"{i}. Token: {token} | "
            f"Decoded: {decoded_token!r} | "
            f"Probability: {probability:.4f}"
        )

# --------------------------------------------------
# 6. Interactive testing
# --------------------------------------------------

if __name__ == "__main__":

    while True:

        prompt = input("\nEnter a prompt (or type 'exit'): ")

        if prompt.lower() == "exit":
            break

        if not prompt.strip():
            print("Please enter some text.")
            continue

        predict_next_token(prompt, top_k=5)