import logging
from operator import attrgetter
from pathlib import Path
from typing import Literal

from fastapi import HTTPException
from fastapi.staticfiles import StaticFiles
from iat_service.iat_app import IATApp
from iat_service.models import IATAppRouters, IATRequest, IATResponse, IATRouterArgs, IATServiceConfig
from iat_service.router import IATRouter
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from agent_pipeline.run_agent import GuidelineStatus, Investigation, investigate
from mock_banking import ComplaintRecord


LOGGER = logging.getLogger(__name__)


class ChatRequest(IATRequest):
    model_config = ConfigDict(alias_generator=None)

    transaction_ref: str = Field(pattern=r"^[0-9]{12}$")


class TimelineEvent(BaseModel):
    event: Literal["TRANSFER", "DEBIT", "CREDIT", "REVERSAL"]
    status: str
    timestamp: AwareDatetime | None = None


def transaction_timeline(transaction: dict | None) -> list[TimelineEvent]:
    if transaction is None:
        return []

    events = [TimelineEvent(event="TRANSFER", status="INITIATED", timestamp=transaction["transaction_at"])]
    for event, status_key, time_key in (
        ("DEBIT", "debit_status", "debited_at"),
        ("CREDIT", "credit_status", "credited_at"),
        ("REVERSAL", "reversal_status", "reversed_at"),
    ):
        status = transaction[status_key]
        timestamp = transaction.get(time_key) if status == "POSTED" else None
        events.append(TimelineEvent(event=event, status=status, timestamp=timestamp))

    dated = sorted((event for event in events if event.timestamp), key=attrgetter("timestamp"))
    return dated + [event for event in events if event.timestamp is None]


def explain_evidence(result: Investigation) -> str | None:
    record = result.transaction
    if record is None:
        return None

    if record["credit_status"] == "POSTED":
        return "The beneficiary’s bank record confirms that the money was credited."
    if record["reversal_status"] == "POSTED":
        return "The sender’s bank record confirms that the reversal was posted back to their account."

    status = record["upi_status"].lower().replace("_", " ")
    debit = record["debit_status"].lower().replace("_", " ")
    credit = record["credit_status"].lower().replace("_", " ")
    reversal = record["reversal_status"].lower().replace("_", " ")
    evidence = (
        f"UPI reports the transfer as {status}. "
        f"The sender debit is {debit}, beneficiary credit is {credit}, and reversal is {reversal}."
    )
    if result.complaint:
        complaint = result.complaint
        if complaint.complaint_status == "OPEN":
            evidence += f" Complaint {complaint.complaint_id} is already open."
        elif complaint.complaint_status == "NOT_FOUND":
            evidence += " The complaint lookup found no existing complaint."
        else:
            evidence += " The complaint status could not be verified."
    if result.sources:
        titles = dict.fromkeys(source["title"] for source in result.sources)
        evidence += f" The recommendation cites {', '.join(titles)}."
    return evidence


class ChatResponse(IATResponse):
    model_config = ConfigDict(alias_generator=None)

    lookup_status: Literal["FOUND", "NOT_FOUND"]
    transaction: dict | None = None
    answer: str
    next_step: str | None = None
    guideline_status: GuidelineStatus
    sources: list[dict[str, str]] = Field(default_factory=list)
    complaint: ComplaintRecord | None = None
    reason: str | None = None
    timeline: list[TimelineEvent] = Field(default_factory=list)


class ChatRouter(IATRouter):
    async def __call__(self, request: ChatRequest) -> ChatResponse:
        try:
            result = await investigate(request.transaction_ref)
        except Exception as error:
            LOGGER.warning("Mock investigation failed", exc_info=True)
            raise HTTPException(status_code=503, detail="The local agent could not complete the lookup.") from error

        return ChatResponse(
            lookup_status="FOUND" if result.transaction else "NOT_FOUND",
            transaction=result.transaction,
            answer=result.summary,
            next_step=result.next_step,
            guideline_status=result.guideline_status,
            sources=result.sources,
            complaint=result.complaint,
            reason=explain_evidence(result),
            timeline=transaction_timeline(result.transaction),
        )


config = IATServiceConfig(routers={
    "chat": IATAppRouters(
        label="chat",
        router_class=ChatRouter,
        router_args=IATRouterArgs(path="/chat", methods=["POST"], response_model=ChatResponse),
    )
})
iat_application = IATApp(
    config=config,
    router_args=list(config.routers.values()),
    middlewares=[],
    shutdown_hooks={},
    health_checks_calls={},
)
app = iat_application.app
app.mount(
    "/ui",
    StaticFiles(directory=Path(__file__).resolve().parents[1] / "frontend", html=True),
    name="ui",
)
