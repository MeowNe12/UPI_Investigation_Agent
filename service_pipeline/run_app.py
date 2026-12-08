"""Prepare and check the Oracle guideline search before starting the local UI."""

import argparse
import asyncio
import os
import sys
from getpass import getpass

import httpx
import oracledb
import uvicorn

from retrieval_pipeline.upi_retrieval import search_guidelines


async def check_guidelines() -> None:
    findings = await search_guidelines("RBI UPI reversal deadline and NPCI UPI Help complaint guidance")
    documents = {result["document_id"] for result in findings["results"]}
    missing = {"RBI_UPI_TAT", "NPCI_UPI_HELP"} - documents
    if missing:
        raise RuntimeError("The Oracle search could not find these indexed sources: " + ", ".join(sorted(missing)))
    print("Oracle guideline search verified: RBI and NPCI citations found.", flush=True)


def main(reindex: bool = False) -> int:
    os.environ.setdefault("IAT_IT_USER", "UPI_APP")
    os.environ.setdefault("IAT_IT_DSN", "localhost:1521/FREEPDB1")
    try:
        if not os.getenv("IAT_IT_PASSWORD"):
            if not sys.stdin.isatty():
                raise RuntimeError("Start the app from a terminal so you can enter the Oracle password.")
            password = getpass(f"Oracle password for {os.environ['IAT_IT_USER']}: ")
            if not password:
                raise RuntimeError("An Oracle password is required for guideline search.")
            os.environ["IAT_IT_PASSWORD"] = password

        if reindex:
            from ingestion_pipeline.run_ingestion import main as index_guidelines

            asyncio.run(index_guidelines())
        asyncio.run(check_guidelines())
    except (RuntimeError, oracledb.Error, httpx.HTTPError) as error:
        print(f"Guideline search check failed: {error}", file=sys.stderr)
        return 1

    uvicorn.run("service_pipeline.app:app", host="127.0.0.1", port=8001, workers=1)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reindex", action="store_true", help="Replace the Oracle guideline rows using the configured PDFs.")
    raise SystemExit(main(reindex=parser.parse_args().reindex))
