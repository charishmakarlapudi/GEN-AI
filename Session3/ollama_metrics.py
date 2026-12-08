
import ollama
import time


MODEL_NAME = "llama3.2"


def generate_response_with_metrics(prompt):

    start_time = time.perf_counter()

    # Send the question to Llama 3.2
    response = ollama.generate(
        model=MODEL_NAME,
        prompt=prompt
    )

    end_time = time.perf_counter()

    # Extract actual response and metrics
    result = {
        "provider": "Ollama",
        "model": MODEL_NAME,
        "prompt": prompt,
        "response": response.response,
        "input_tokens": response.prompt_eval_count,
        "output_tokens": response.eval_count,
        "total_duration_ms": (end_time - start_time) * 1000,
        "ollama_total_duration_ms": response.total_duration / 1_000_000,
        "prompt_eval_duration_ms": response.prompt_eval_duration / 1_000_000,
        "generation_duration_ms": response.eval_duration / 1_000_000
    }

    return result


if __name__ == "__main__":

    question = input("Enter your DSA question: ")

    result = generate_response_with_metrics(question)

    print("\n--- Llama 3.2 Response ---")
    print(result["response"])

    print("\n--- Actual Usage Metrics ---")
    print("Provider:", result["provider"])
    print("Model:", result["model"])
    print("Input tokens:", result["input_tokens"])
    print("Output tokens:", result["output_tokens"])
    print("Total duration (ms):", round(result["total_duration_ms"], 2))
    print("Ollama generation duration (ms):",
          round(result["ollama_total_duration_ms"], 2))
