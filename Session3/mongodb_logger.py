
from pymongo import MongoClient
from datetime import datetime, timezone


class MongoDBLogger:

    def __init__(self):
        self.client = MongoClient(
            "mongodb://localhost:27017",
            serverSelectionTimeoutMS=5000
        )

        self.db = self.client["2500032045"]
        self.collection = self.db["CSE1"]

        # Verify MongoDB connection
        self.client.admin.command("ping")

        print("MongoDB Logger connected successfully!")

    def log_request(self, result):

        log_record = {
            "provider": result["provider"],
            "model": result["model"],
            "prompt": result["prompt"],
            "response": result["response"],
            "input_tokens": result["input_tokens"],
            "output_tokens": result["output_tokens"],
            "total_duration_ms": result["total_duration_ms"],
            "ollama_total_duration_ms": result["ollama_total_duration_ms"],
            "prompt_eval_duration_ms": result["prompt_eval_duration_ms"],
            "generation_duration_ms": result["generation_duration_ms"],
            "request_time": datetime.now(timezone.utc),
            "status": "success"
        }

        inserted_record = self.collection.insert_one(log_record)

        print("Request logged successfully!")
        print("MongoDB Record ID:", inserted_record.inserted_id)
