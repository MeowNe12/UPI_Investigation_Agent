import asyncio
import json
from array import array
from io import BytesIO
from pathlib import Path
from urllib.parse import urldefrag

import oracledb
import pdfplumber
from iat_rag_ingestion.components.indexers.base import BaseIndexer
from iat_rag_ingestion.components.parsers.parser_processor import ParserProcessor
from iat_rag_ingestion.core.core import IATIngestionPipeline
from iat_rag_ingestion.models.document_models import DocumentStructure, ParsedDocument

from create_ingestion_table import TABLE, database_settings
from local_embeddings import LocalQwenEmbeddings


ROOT = Path(__file__).resolve().parents[1]
KB = ROOT / "knowledge-base"
DOCUMENTS = KB / "documents"


def read_sources():
    sources = json.loads((KB / "sources.json").read_text(encoding="utf-8"))
    documents = {(KB / source["ingestion_file"]).resolve(): source for source in sources}
    if (
        not documents
        or len(documents) != len(sources)
        or len({source["document_id"] for source in sources}) != len(sources)
        or set(documents) != {path.resolve() for path in DOCUMENTS.glob("*.pdf")}
    ):
        raise ValueError("Source register must match the guideline PDFs with unique IDs.")
    return documents


def extract_section(page, section):
    if table_row := section.get("table_row"):
        rows = [
            row for table in page.extract_tables() for row in table
            if any(cell and table_row["match"].casefold() in " ".join(cell.split()).casefold() for cell in row)
        ]
        if len(rows) != 1:
            raise ValueError(f"Expected one table row matching {table_row['match']!r}.")
        fields = {
            label: " ".join((rows[0][column] or "").split())
            for label, column in table_row["columns"].items()
        }
        if not fields or not all(fields.values()):
            raise ValueError("The selected guideline table row contains an empty required cell.")
        return "\n".join(f"{label}: {value}" for label, value in fields.items())

    lines = [" ".join(line.split()) for line in (page.extract_text() or "").splitlines()]
    excerpts = []
    for excerpt in section["excerpts"]:
        start = lines.index(excerpt["start"])
        end = lines.index(excerpt["end"], start + 1) if "end" in excerpt else len(lines)
        if end <= start + 1:
            raise ValueError(f"No passage found after {excerpt['start']!r}.")
        excerpts.append("\n".join(lines[start:end]))
    return "\n\n".join(excerpts)


class ReviewedPDFParser(ParserProcessor):
    def _parse_document(self, raw_doc, config, logging_config=None):
        path = Path(raw_doc.metadata["path"]).resolve()
        try:
            source = read_sources()[path]
            metadata = {key: value for key, value in source.items() if key != "sections"}
            metadata["path"] = str(path)
            structures = []
            base_url, _ = urldefrag(source["source_reference"])
            with pdfplumber.open(BytesIO(raw_doc.content)) as pdf:
                for section in source["sections"]:
                    page_number = section["page"]
                    if not 1 <= page_number <= len(pdf.pages):
                        raise ValueError(f"Page {page_number} is outside {path.name}.")
                    text = extract_section(pdf.pages[page_number - 1], section)
                    if not text.strip():
                        raise ValueError(f"No guideline text extracted from {path.name} page {page_number}.")
                    structures.append(DocumentStructure(
                        structure_type="text",
                        content=f"{section['label']}\n\n{text}",
                        metadata={
                            **metadata,
                            "section": section["label"],
                            "page_number": page_number,
                            "source_reference": f"{base_url}#page={page_number}",
                        },
                    ))
            parsed = ParsedDocument(id=raw_doc.id, structures=structures, metadata=metadata)
            return str(raw_doc.id), str(path), parsed, None
        except (KeyError, TypeError, ValueError) as error:
            return str(raw_doc.id), str(path), None, error


class LocalOracleIndexer(BaseIndexer):
    async def process_chunks_batch(self, chunker_queue, checkpointer=None):
        chunks = []
        while True:
            batch = await chunker_queue.get()
            chunker_queue.task_done()
            if batch is None:
                break
            chunks.extend(batch)
        await self.index(chunks)
        return {"successful": len(chunks), "failed": 0}

    async def index(self, chunks):
        expected = {
            (source["document_id"], section["page"], section["label"])
            for source in read_sources().values()
            for section in source["sections"]
        }
        indexed = {(chunk.metadata["document_id"], chunk.metadata["page_number"], chunk.metadata["section"]) for chunk in chunks}
        if not expected or indexed != expected:
            raise RuntimeError("The SDK did not produce chunks for every selected guideline section.")
        texts = [chunk.text for chunk in chunks]
        vectors = await LocalQwenEmbeddings().aembed_documents(texts)
        rows = [
            (text, array("f", vector), json.dumps(chunk.metadata))
            for text, vector, chunk in zip(texts, vectors, chunks, strict=True)
        ]
        await asyncio.to_thread(self.replace_index, rows)
        self.indexed_count = len(rows)

    @staticmethod
    def replace_index(rows):
        # Keep the old corpus available until a complete replacement can commit.
        with oracledb.connect(**database_settings()) as connection, connection.cursor() as cursor:
            cursor.execute(f"LOCK TABLE {TABLE} IN EXCLUSIVE MODE")
            cursor.execute(f"DELETE FROM {TABLE}")
            cursor.setinputsizes(oracledb.DB_TYPE_CLOB, oracledb.DB_TYPE_VECTOR, oracledb.DB_TYPE_CLOB)
            cursor.executemany(
                f"INSERT INTO {TABLE} (text, embedding, metadata) VALUES (:1, :2, :3)",
                rows,
            )
            connection.commit()

    async def cleanup(self):
        pass


class UPIIngestionPipeline(IATIngestionPipeline):
    def with_parser(self):
        self._parser = ReviewedPDFParser(
            self.config_manager.parser_config,
            self.config_manager.validator_config,
            self._source_config,
            self.config_manager.logging_config,
        )
        return self

    def with_indexer(self):
        self._indexer = LocalOracleIndexer()
        return self
