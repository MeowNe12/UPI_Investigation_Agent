import asyncio
import os

from create_ingestion_table import database_settings
from ingestion_pipeline.upi_ingestion import ROOT, UPIIngestionPipeline, read_sources


async def main():
    database_settings()
    read_sources()
    os.chdir(ROOT)
    pipeline = await (
        UPIIngestionPipeline(config_path=ROOT / "ingestion_pipeline" / "ingestion_config.yaml")
        .with_loader(source_name="reviewed_documents")
        .with_parser()
        .with_chunker()
        .with_indexer()
        .build()
    )
    await pipeline.process_documents_in_batches()
    count = getattr(pipeline.indexer, "indexed_count", 0)
    if not count:
        raise RuntimeError("No guideline chunks were written. Check the ingestion logs.")
    print(f"Indexed {count} guideline chunks.")


if __name__ == "__main__":
    asyncio.run(main())
