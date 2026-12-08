
from pymongo import MongoClient


# Connect to MongoDB
client = MongoClient(
    "mongodb://localhost:27017",
    serverSelectionTimeoutMS=5000
)

# Select database and collection
db = client["2500032045"]
collection = db["CSE1"]

# Verify connection
client.admin.command("ping")

print("Connected to MongoDB successfully!")

# Retrieve all stored LLM request records
records = collection.find().sort("_id", -1)

print("\n========== STORED LLM REQUEST LOGS ==========")

for record in records:

    print("\n--------------------------------------")
    print("Record ID:", record["_id"])
    print("Provider:", record["provider"])
    print("Model:", record["model"])
    print("Prompt:", record["prompt"])
    print("Response:", record["response"])
    print("Input Tokens:", record["input_tokens"])
    print("Output Tokens:", record["output_tokens"])
    print("Application Latency (ms):",
          round(record["total_duration_ms"], 2))
    print("Status:", record["status"])
    print("Request Time:", record["request_time"])

client.close()
