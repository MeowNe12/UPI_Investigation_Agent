import json

from iat_common.db import OracleDB
from iat_common.models.database import IATDBConfig
from iat_rag_retrieval.models import RetrievalQueryConfig
from iat_rag_retrieval.retriever import IATRAGRetriever

from create_ingestion_table import TABLE, database_settings
from local_embeddings import LocalQwenEmbeddings


def decode_metadata(value):
    if hasattr(value, "read"):
        value = value.read()

    if isinstance(value, (str, bytes, bytearray)):
        value = json.loads(value)

    if not isinstance(value, dict):
        raise TypeError("Expected a JSON metadata object.")

    return value


async def search_guidelines(question, limit=3):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must not be empty.")

    if not 1 <= limit <= 5:
        raise ValueError("Result limit must be between 1 and 5.")

    settings = database_settings()
    embeddings = LocalQwenEmbeddings()
    query_vector = await embeddings.aembed_query(question.strip())

    database = OracleDB(
        config=IATDBConfig(
            **settings,
            min_pool_size=1,
            max_pool_size=2,
        ),
        auth_config=None,
    )

    try:
        query_config = RetrievalQueryConfig(
            query=f"""
                SELECT
                    id AS CHUNK_ID,
                    text AS CONTENT,
                    1 - VECTOR_DISTANCE(
                        embedding,
                        TO_VECTOR(:query_vector, 1024, FLOAT32),
                        COSINE
                    ) AS SCORE,
                    metadata AS METADATA
                FROM {TABLE}
                ORDER BY SCORE DESC, CHUNK_ID
                FETCH FIRST :result_limit ROWS ONLY
            """,
            params={
                "query_vector": json.dumps(query_vector),
                "result_limit": limit,
            },
            id_col="CHUNK_ID",
            content_col="CONTENT",
            score_col="SCORE",
            additional_metadata_cols=["METADATA"],
            retrieval_source="upi_guidelines_oracle",
            retrieval_method="semantic",
        )

        results = await IATRAGRetriever(
            db=database
        ).fetch_result_single_retrieval(query_config)

        passages = []
        for result in results:
            metadata = decode_metadata(result.result_metadata["METADATA"])
            passages.append({
                "chunk_id": result.id,
                "text": result.content,
                "similarity_score": result.score,
                "document_id": metadata["document_id"],
                "document_title": metadata["title"],
                "section": metadata["section"],
                "source_reference": metadata["source_reference"],
            })

        return {
            "status": "CANDIDATES" if passages else "INSUFFICIENT_EVIDENCE",
            "results": passages,
        }
    finally:
        closed = await database.close(force=True)
        if not closed:
            print("Warning: database pool cleanup reported a failure.")
