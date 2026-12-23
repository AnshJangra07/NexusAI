import logging
import sys
from typing import Any

import structlog

from backend.app.core.config import settings

"""
return JSON log:
{
"event" : "rag_query_failed",
"level" : "error",
"timestamp" : "2026-01-01T10:00:00Z",
"used_id" : "123",
"request_id" : "abc-xyz"
}

log_level
   log_level: str = "INFO"
--
INFO-> normal useful logs in prod.
DEBUG-> detailed logs in dev
ERROR-> only show errors

"""


def configure_logging() -> None:
    log_level = getattr(
        logging,
        settings.log_level.upper(),
        logging.INFO,
    )

    shared_processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(
            fmt="iso",
            utc=True,
        ),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    formatter = structlog.stdlib.ProcessorFormatter(
        processor=structlog.processors.JSONRenderer(),
        foreign_pre_chain=shared_processors,
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(log_level)

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name)


# uv run python -c "from backend.app.core.logging import configure_logging, get_logger; configure_logging(); logger = get_logger('test'); logger.info('logging_configured', app='rag-app')"
# output:
# {"app": "rag-app", "event": "logging_configured", "logger": "test", "level": "info", "timestamp": "2026-12-14T18:38:40.143149Z"}
