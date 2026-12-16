"""chunks.embedding: a Voyage vector per Syllabus chunk, for hybrid search (#55)

``vector(1024)`` (``voyage-3.5-lite`` at ``EMBEDDING_DIM``), nullable: a chunk whose embedding
failed is still stored and found by keyword search. The HNSW index uses cosine distance, the
distance ``search_syllabus`` ranks by.

Revision ID: 0011
Revises: 0010
"""

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector

revision = "0011"
down_revision = "0010"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.add_column("chunks", sa.Column("embedding", Vector(1024)))
    op.create_index(
        "ix_chunks_embedding",
        "chunks",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )


def downgrade() -> None:
    # The extension stays: dropping it is not this migration's to do.
    op.drop_index("ix_chunks_embedding", table_name="chunks")
    op.drop_column("chunks", "embedding")
