import os
from contextlib import contextmanager
from typing import Dict, Any

from config import settings


def setup_langsmith():
    if settings.tracing_ready:
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_API_KEY"] = settings.LANGSMITH_API_KEY
        os.environ["LANGSMITH_PROJECT"] = settings.LANGSMITH_PROJECT
        os.environ["LANGSMITH_ENDPOINT"] = settings.LANGSMITH_ENDPOINT
    else:
        os.environ["LANGSMITH_TRACING"] = "false"


@contextmanager
def traced_step(name: str, metadata: Dict[str, Any] = None):
    """
    Lightweight tracing wrapper.
    If LangSmith is enabled, this keeps env ready.
    If not, it safely does nothing.
    """
    setup_langsmith()
    try:
        yield
    except Exception:
        raise