import argparse
import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Annotated, Literal
from zoneinfo import ZoneInfo

import httpx
import oracledb
import yaml
from iat_agent.interfaces.interfaces import ConfigCrate, InputCrate
from iat_agent.pipelines.pipeline import IATAgentPipeline
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from openai import APIError
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from agent_pipeline.upi_tools import LookupTransactionInput
from create_ingestion_table import DatabaseSettingsError
from mock_banking import ComplaintRecord
from retrieval_pipeline.upi_retrieval import search_guidelines


CONFIG_PATH = Path(__file__).with_name("agent_config.yaml")
SOURCE_REGISTER = CONFIG_PATH.parents[1] / "knowledge-base" / "sources.json"
TOOL_NAME = "lookup_transaction"
COMPLAINT_TOOL_NAME = "lookup_complaint_status"
MODEL_TIMEOUT_SECONDS = 120
INDIA = ZoneInfo("Asia/Kolkata")
LOGGER = logging.getLogger(__name__)
GuidelineStatus = Literal["AVAILABLE", "UNAVAILABLE", "NOT_CONFIGURED", "NOT_REQUIRED"]


class AgentDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    deadline_citation_id: str | None
    summary: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=800)]
    next_step: Annotated[str, StringConstraints(strip_whitespace=True, min_length=15, max_length=800)]
    citation_ids: list[str] = Field(max_length=5)


@dataclass
class Investigation:
    transaction: dict | None
    summary: str
    guideline_status: GuidelineStatus
    next_step: str | None = None
    sources: list[dict[str, str]] = field(default_factory=list)
    complaint: ComplaintRecord | None = None


def summarize_evidence(transaction: dict) -> str:
    fields = {"debit_status": "Sender debit", "credit_status": "Beneficiary credit", "reversal_status": "Reversal"}
    return "\n".join(
        f"{label}: {transaction[key].replace('_', ' ').lower()}."
        for key, label in fields.items()
    )


async def retrieve_passages(transaction: dict) -> tuple[GuidelineStatus, list[dict]]:
    try:
        findings = await search_guidelines(
            "UPI person-to-person funds transfer. "
            f"UPI status: {transaction['upi_status']}. Sender debit: {transaction['debit_status']}. "
            f"Beneficiary credit: {transaction['credit_status']}. Reversal: {transaction['reversal_status']}. "
            "Look for RBI failed-transfer reversal guidance and NPCI support steps."
        )
    except DatabaseSettingsError as error:
        LOGGER.warning("Oracle guideline search is not configured: %s", error)
        return "NOT_CONFIGURED", []
    except (RuntimeError, oracledb.Error, httpx.HTTPError):
        LOGGER.warning("UPI guideline retrieval is unavailable", exc_info=True)
        return "UNAVAILABLE", []

    sources = {
        source["document_id"]: source
        for source in json.loads(SOURCE_REGISTER.read_text(encoding="utf-8"))
    }
    passages = []
    for passage in findings["results"]:
        source = sources[passage["document_id"]]
        conditions = source.get("applicable_when", {})
        excluded = any(
            all(transaction.get(field) == value for field, value in rule.items())
            for rule in source.get("excluded_when", [])
        )
        if not excluded and all(transaction.get(field) == value for field, value in conditions.items()):
            passages.append({**passage, "reversal_deadline_days": source.get("reversal_deadline_days")})
    return ("AVAILABLE" if findings["results"] else "UNAVAILABLE"), passages


async def check_complaint(pipeline: IATAgentPipeline, transaction: dict) -> ComplaintRecord | None:
    reference = transaction["transaction_ref"]
    fields = ("transaction_ref", "upi_status", "debit_status", "credit_status", "reversal_status")
    evidence = {field: transaction[field] for field in fields}
    try:
        result = await asyncio.wait_for(
            pipeline.lowcode_pipeline_async(
                pipeline_input=InputCrate(pipeline_placeholders={
                    "messages": [HumanMessage(content=json.dumps(evidence))],
                }),
                predefined_runtime_graph_label="complaint_graph",
                framework_config={"recursion_limit": 8},
            ),
            timeout=MODEL_TIMEOUT_SECONDS,
        )
        for message in reversed(result.output["messages"]):
            if isinstance(message, ToolMessage) and message.name == COMPLAINT_TOOL_NAME:
                complaint = ComplaintRecord.model_validate_json(message.content)
                if complaint.transaction_ref != reference:
                    raise RuntimeError("The complaint record did not match the investigated transaction.")
                return complaint
    except (APIError, RuntimeError, TimeoutError, ValueError) as error:
        LOGGER.warning("Qwen complaint check did not complete for %s: %s", reference, type(error).__name__)
        return ComplaintRecord(transaction_ref=reference, complaint_status="UNKNOWN")
    return None


def verify_decision_text(decision: AgentDecision, transaction: dict, complaint: ComplaintRecord | None) -> None:
    prose = f"{decision.summary}\n{decision.next_step}"
    if re.search(r"\b(?:next_step|revision_required|deadline_citation_id)\b", prose, re.I):
        raise ValueError("INTERNAL_FIELD_IN_PROSE")
    if transaction["credit_status"] == "POSTED":
        beneficiary = re.search(r"\b(?:beneficiary|recipient|receiver|payee)\b", decision.next_step, re.I)
        credit = re.search(r"\b(?:received|credited|got|reached)\b", decision.next_step, re.I)
        if not beneficiary or not credit:
            raise ValueError("CONFIRMED_RECEIPT_OMITTED")

    if re.search(r"\b\d+\s*(?:(?:business|calendar|working)\s+)?(?:minutes?|hours?|days?|weeks?|months?)\b", prose, re.I):
        raise ValueError("UNSUPPORTED_TIME_ESTIMATE")
    if transaction["credit_status"] == "UNKNOWN" and re.search(
        r"\b(?:not|never)\s+(?:yet\s+)?(?:receive[ds]?|credit(?:ed)?)\b", prose, re.I,
    ):
        raise ValueError("UNCONFIRMED_CREDIT_STATED_AS_NON_RECEIPT")
    if complaint and complaint.complaint_status == "OPEN" and complaint.complaint_id not in decision.next_step:
        raise ValueError("VERIFIED_COMPLAINT_ID_OMITTED")


async def generate_decision(
    pipeline: IATAgentPipeline,
    context: dict,
    transaction: dict,
    complaint: ComplaintRecord | None,
) -> AgentDecision:
    for attempt in range(2):
        result = await asyncio.wait_for(
            pipeline.lowcode_pipeline_async(
                pipeline_input=InputCrate(pipeline_placeholders={
                    "messages": [HumanMessage(content=json.dumps(context, ensure_ascii=False))],
                }),
                predefined_runtime_graph_label="investigation_graph",
            ),
            timeout=MODEL_TIMEOUT_SECONDS,
        )
        final = result.output["messages"][-1]
        if not isinstance(final, AIMessage) or not isinstance(final.content, str):
            raise RuntimeError("Qwen returned no decision text.")
        if final.response_metadata.get("finish_reason") == "length":
            raise RuntimeError("Qwen returned an incomplete decision.")
        payload = final.content.rsplit("</think>", 1)[-1].strip()
        decision = AgentDecision.model_validate_json(payload)
        try:
            verify_decision_text(decision, transaction, complaint)
            return decision
        except ValueError as error:
            if attempt == 1:
                raise
            context = {**context, "revision_required": str(error)}
    raise RuntimeError("Qwen returned no verified decision.")


async def investigate(transaction_ref: str) -> Investigation:
    reference = LookupTransactionInput(transaction_ref=transaction_ref).transaction_ref
    with CONFIG_PATH.open(encoding="utf-8") as source:
        config = ConfigCrate(**yaml.safe_load(source))
    config.lambdas[TOOL_NAME].lambda_schema = LookupTransactionInput
    config.lambdas[COMPLAINT_TOOL_NAME].config = reference
    config.llms["local_model"].kwargs["extra_body"]["response_format"] = {
        "type": "json_schema",
        "json_schema": {"name": "upi_decision", "strict": True, "schema": AgentDecision.model_json_schema()},
    }
    pipeline = await IATAgentPipeline.instantiate(config)
    logging.getLogger("iat-agent").setLevel(logging.WARNING)

    # Always collect the banking evidence before asking Qwen to decide.
    content = await pipeline.lambdas[TOOL_NAME].ainvoke({"transaction_ref": reference})
    evidence = json.loads(content)
    if evidence.get("transaction", evidence).get("transaction_ref") != reference:
        raise RuntimeError("The lookup returned a different transaction reference.")
    if evidence["lookup_status"] == "NOT_FOUND":
        return Investigation(None, "No mock transaction matched this reference. Check the reference and try again.", "NOT_REQUIRED")

    transaction = evidence["transaction"]
    complaint = await check_complaint(pipeline, transaction)
    guideline_status, passages = await retrieve_passages(transaction)
    available_sources = {f"P{number}": passage for number, passage in enumerate(passages, start=1)}
    today = datetime.now(INDIA).date()
    transaction_date = datetime.fromisoformat(transaction["transaction_at"]).astimezone(INDIA).date()
    deadlines = {}
    if transaction["reversal_status"] != "POSTED":
        for citation_id, passage in available_sources.items():
            if (days := passage["reversal_deadline_days"]) is not None:
                deadlines[citation_id] = transaction_date + timedelta(days=days)
    context = {
        "transaction": {
            field: value for field, value in transaction.items()
            if field not in {"amount_paise", "debited_at", "credited_at"}
        },
        "complaint": complaint.model_dump() if complaint else None,
        "transaction_date_ist": transaction_date.isoformat(),
        "as_of_date_ist": today.isoformat(),
        "verified_deadlines": [
            {"citation_id": citation_id, "due_date_ist": deadline.isoformat(), "overdue": deadline < today}
            for citation_id, deadline in deadlines.items()
        ],
        "guidelines": [
            {
                "id": citation_id,
                "title": passage["document_title"],
                "section": passage["section"],
                "text": passage["text"],
            }
            for citation_id, passage in available_sources.items()
        ],
    }

    try:
        decision = await generate_decision(pipeline, context, transaction, complaint)
        inline_citations = re.findall(r"\bP[1-9][0-9]*\b", f"{decision.summary}\n{decision.next_step}")
        citation_ids = dict.fromkeys([*decision.citation_ids, *inline_citations])
        next_step = decision.next_step
        if deadline_id := decision.deadline_citation_id:
            citation_ids[deadline_id] = None
        if citation_ids.keys() - available_sources.keys():
            raise RuntimeError("Qwen cited a passage it did not receive.")
        if deadline_id:
            deadline = deadlines.get(deadline_id)
            if deadline is None:
                raise RuntimeError("Qwen cited a deadline that was not verified.")
            deadline_text = f"Reversal deadline: {deadline:%d %b %Y}"
            if deadline < today:
                deadline_text += " (overdue)"
            next_step = f"{deadline_text}. {next_step}"
    except (APIError, RuntimeError, TimeoutError, ValueError, IndexError) as error:
        details = error.errors(include_url=False, include_input=False) if isinstance(error, ValidationError) else str(error)
        LOGGER.warning("Qwen decision was unavailable for %s: %s", reference, details)
        return Investigation(transaction, summarize_evidence(transaction), guideline_status, complaint=complaint)

    sources = [
        {"title": passage["document_title"], "section": passage["section"], "url": passage["source_reference"]}
        for passage in (available_sources[citation_id] for citation_id in citation_ids)
    ]
    return Investigation(transaction, decision.summary, guideline_status, next_step, sources, complaint)


def main() -> None:
    parser = argparse.ArgumentParser(description="Investigate a mock UPI transaction.")
    parser.add_argument("transaction_ref", help="12-digit UPI transaction reference")
    args = parser.parse_args()
    result = asyncio.run(investigate(args.transaction_ref))
    status = "FOUND" if result.transaction else "NOT_FOUND"
    print(f"[Tool result] lookup_transaction: {status}")
    if result.transaction:
        print(json.dumps(result.transaction, indent=2))
    if result.complaint:
        print(f"[Tool result] lookup_complaint_status: {result.complaint.model_dump_json()}")
    print(f"\nAssistant: {result.summary}")
    if result.next_step:
        print(f"\nNext step: {result.next_step}")
    for source in result.sources:
        print(f"- {source['title']} ({source['section']}): {source['url']}")


if __name__ == "__main__":
    main()
