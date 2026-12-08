"""Data package."""
from src.data.make_dataset import generate_credit_fraud_dataset, download_or_generate_dataset

__all__ = ["generate_credit_fraud_dataset", "download_or_generate_dataset"]
