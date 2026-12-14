"""SQLAlchemy declarative base and constraint naming configuration."""

from sqlalchemy import MetaData
from sqlalchemy.orm import DeclarativeBase

# Predictable constraint and index names help Alembic generate clean migrations.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    """Base class inherited by all SQLAlchemy ORM models.

    Every table model registers itself on ``Base.metadata`` so SQLAlchemy and
    Alembic can track and migrate the PostgreSQL schema.
    """

    metadata = MetaData(naming_convention=NAMING_CONVENTION)


__all__ = ["Base"]
