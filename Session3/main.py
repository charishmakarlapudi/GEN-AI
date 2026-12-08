
from ollama_metrics import generate_response_with_metrics
from mongodb_logger import MongoDBLogger


# Step 1: Connect to MongoDB
try:
    logger = MongoDBLogger()

except Exception as e:
    print("MongoDB connection failed:", e)
    logger = None


# Step 2: Get student's question
question = input("Enter your DSA question: ")


# Step 3: Generate LLM response
try:
    result = generate_response_with_metrics(question)

    print("\n--- Llama 3.2 Response ---")
    print(result["response"])

    print("\n--- Usage Metrics ---")
    print("Input tokens:", result["input_tokens"])
    print("Output tokens:", result["output_tokens"])
    print("Application latency (ms):",
          round(result["total_duration_ms"], 2))

    # Step 4: Store response in MongoDB
    if logger is not None:

        try:
            logger.log_request(result)

        except Exception as e:
            print("MongoDB logging failed:", e)

except Exception as e:
    print("\nLLM request failed:", e)


# Step 5: Close MongoDB connection
if logger is not None:
    logger.client.close()
