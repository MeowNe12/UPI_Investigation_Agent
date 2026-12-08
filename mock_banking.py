"""Read synthetic UPI transaction records for the local demo."""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, model_validator


TRANSACTIONS_FILE = Path(__file__).with_name("mock_data") / "transactions.json"
COMPLAINTS_FILE = TRANSACTIONS_FILE.with_name("complaints.json")


class ComplaintRecord(BaseModel):
    transaction_ref: str
    complaint_status: Literal["OPEN", "NOT_FOUND", "UNKNOWN"]
    complaint_id: str | None = None

    @model_validator(mode="after")
    def check_complaint_id(self):
        if (self.complaint_status == "OPEN") != bool(self.complaint_id):
            raise ValueError("A complaint ID is required for an open complaint only.")
        return self


def lookup_transaction(transaction_ref: str) -> dict:
    """Find a mock transaction by its reference, preserving leading zeros."""
    reference = transaction_ref.strip()
    with TRANSACTIONS_FILE.open(encoding="utf-8") as source:
        transactions = json.load(source)

    for transaction in transactions:
        if transaction["transaction_ref"] == reference:
            return {"lookup_status": "FOUND", "transaction": transaction}

    return {"lookup_status": "NOT_FOUND", "transaction_ref": reference}


def lookup_complaint(transaction_ref: str) -> ComplaintRecord:
    with COMPLAINTS_FILE.open(encoding="utf-8") as source:
        complaints = json.load(source)
    for complaint in complaints:
        if complaint["transaction_ref"] == transaction_ref:
            return ComplaintRecord.model_validate(complaint)
    return ComplaintRecord(transaction_ref=transaction_ref, complaint_status="NOT_FOUND")
