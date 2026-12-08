import os

import oracledb


TABLE = "UPI_GUIDELINE_EMBEDDINGS"
DB_KEYS = {"user": "IAT_IT_USER", "password": "IAT_IT_PASSWORD", "dsn": "IAT_IT_DSN"}


class DatabaseSettingsError(RuntimeError):
    """The current process is missing its Oracle connection settings."""


def database_settings() -> dict[str, str]:
    missing = [key for key in DB_KEYS.values() if not os.getenv(key)]
    if missing:
        raise DatabaseSettingsError("Set these Oracle environment variables: " + ", ".join(missing))
    return {parameter: os.environ[key] for parameter, key in DB_KEYS.items()}


def main() -> None:
    with oracledb.connect(**database_settings()) as connection, connection.cursor() as cursor:
        cursor.execute(f"""
            CREATE TABLE IF NOT EXISTS {TABLE} (
                id NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                text CLOB NOT NULL,
                preserved_original_text CLOB,
                embedding VECTOR(1024, FLOAT32) NOT NULL,
                metadata CLOB NOT NULL CHECK (metadata IS JSON),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
    print(f"Ready: {TABLE}")


if __name__ == "__main__":
    main()
