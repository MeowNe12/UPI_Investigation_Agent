"""Serve the demo transaction records over a local HTTP API."""

from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Path
from pydantic import BaseModel

from mock_banking import ComplaintRecord, lookup_complaint, lookup_transaction


app = FastAPI(title="Mock UPI Banking API")


class TransactionReference(BaseModel):
    transaction_ref: str


class TransactionSummary(TransactionReference):
    amount_paise: int
    transaction_at: str
    upi_status: str


class DebitRecord(TransactionReference):
    debit_status: str
    debited_at: str | None = None


class CreditRecord(TransactionReference):
    credit_status: str
    credited_at: str | None = None


class ReversalRecord(TransactionReference):
    reversal_status: str
    reversed_at: str | None


def find_record(ref: Annotated[str, Path(pattern=r"^[0-9]{12}$")]) -> dict:
    result = lookup_transaction(ref)
    if result["lookup_status"] == "NOT_FOUND":
        raise HTTPException(status_code=404, detail="Transaction reference not found.")
    return result["transaction"]


Record = Annotated[dict, Depends(find_record)]


@app.get("/transactions/{ref}", response_model=TransactionSummary)
def transaction_summary(record: Record) -> dict:
    return record


@app.get("/transactions/{ref}/debit", response_model=DebitRecord)
def debit_record(record: Record) -> dict:
    return record


@app.get("/transactions/{ref}/credit", response_model=CreditRecord)
def credit_record(record: Record) -> dict:
    return record


@app.get("/transactions/{ref}/reversal", response_model=ReversalRecord)
def reversal_record(record: Record) -> dict:
    return record


@app.get("/transactions/{ref}/complaint", response_model=ComplaintRecord)
def complaint_record(record: Record) -> ComplaintRecord:
    return lookup_complaint(record["transaction_ref"])
