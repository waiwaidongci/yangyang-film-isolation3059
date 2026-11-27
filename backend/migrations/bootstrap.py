from sqlalchemy import inspect, text

from src.config.database import Base, engine
from src.models import account, dataset, review, run  # noqa: F401


def bootstrap():
    Base.metadata.create_all(engine)
    _ensure_columns()


def _ensure_columns():
    """Add the calibration column to an existing analysis_runs table in place."""
    inspector = inspect(engine)
    if 'analysis_runs' not in inspector.get_table_names():
        return
    columns = {column['name'] for column in inspector.get_columns('analysis_runs')}
    if 'calibration' not in columns:
        with engine.begin() as connection:
            connection.execute(text('ALTER TABLE analysis_runs ADD COLUMN calibration JSON'))
