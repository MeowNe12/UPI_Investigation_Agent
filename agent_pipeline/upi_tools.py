import json
import os

import httpx
from iat_agent.lambdas.lambda_type import LambdaFunction
from pydantic import BaseModel, Field

from mock_banking import ComplaintRecord


DEFAULT_BANKING_API_URL = "http://127.0.0.1:8002"


def get_transaction_evidence(transaction_ref: str) -> dict:
    base_url = os.getenv("MOCK_BANKING_API_URL", DEFAULT_BANKING_API_URL)
    path = f"/transactions/{transaction_ref}"
    try:
        with httpx.Client(base_url=base_url, timeout=5, trust_env=False) as client:
            summary = client.get(path)
            if summary.status_code == 404:
                return {"lookup_status": "NOT_FOUND", "transaction_ref": transaction_ref}
            summary.raise_for_status()
            transaction = summary.json()
            if transaction["transaction_ref"] != transaction_ref:
                raise RuntimeError("The mock banking API returned a different transaction reference.")

            for endpoint in ("debit", "credit", "reversal"):
                response = client.get(f"{path}/{endpoint}")
                response.raise_for_status()
                record = response.json()
                if record["transaction_ref"] != transaction_ref:
                    raise RuntimeError(f"The mock {endpoint} API returned a different transaction reference.")
                transaction.update(record)
    except httpx.RequestError as error:
        raise RuntimeError("Could not reach the mock banking API. Check that it is running on port 8002 or at MOCK_BANKING_API_URL.") from error
    except httpx.HTTPStatusError as error:
        raise RuntimeError(f"The mock banking API returned HTTP {error.response.status_code}.") from error

    return {"lookup_status": "FOUND", "transaction": transaction}


class LookupTransactionInput(BaseModel):
    transaction_ref: str = Field(
        pattern=r"^[0-9]{12}$",
        description="The exact 12-digit UPI transaction reference, as a string.",
    )


class LookupTransaction(LambdaFunction):
    def __call__(self, transaction_ref: str) -> str:
        return json.dumps(get_transaction_evidence(transaction_ref))


class LookupComplaintStatus(LambdaFunction):
    def __call__(self) -> str:
        reference = self.config
        base_url = os.getenv("MOCK_BANKING_API_URL", DEFAULT_BANKING_API_URL)
        try:
            with httpx.Client(base_url=base_url, timeout=5, trust_env=False) as client:
                response = client.get(f"/transactions/{reference}/complaint")
                response.raise_for_status()
                record = ComplaintRecord.model_validate(response.json())
            if record.transaction_ref != reference:
                raise ValueError("The mock complaint API returned a different reference.")
        except (httpx.HTTPError, ValueError) as error:
            self.logger.warning("Mock complaint lookup failed for %s: %s", reference, error)
            record = ComplaintRecord(transaction_ref=reference, complaint_status="UNKNOWN")
        return record.model_dump_json()
