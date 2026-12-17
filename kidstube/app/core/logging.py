"""Logging configuration for kidstube."""

from __future__ import annotations

import logging
import sys


def setup_logging(level: str = "INFO") -> None:
    """Configure structured console logging once for all `app.*` modules."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Own a single StreamHandler on the `app` logger with propagate=False so lazy ML imports
    # (transformers/bitsandbytes/absl) adding handlers to the root logger never duplicate logs.
    root_logger = logging.getLogger()
    for existing in list(root_logger.handlers):
        if type(existing).__name__ != "LogCaptureHandler":
            root_logger.removeHandler(existing)

    app_logger = logging.getLogger("app")
    app_logger.disabled = False
    app_logger.setLevel(numeric_level)
    app_logger.propagate = False
    app_logger.handlers.clear()
    for logger_name, logger_obj in list(logging.Logger.manager.loggerDict.items()):
        if (logger_name == "app" or logger_name.startswith("app.")) and isinstance(
            logger_obj, logging.Logger
        ):
            logger_obj.disabled = False
            if logger_name != "app":
                logger_obj.handlers.clear()
                logger_obj.propagate = True

    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(numeric_level)
    handler.setFormatter(formatter)
    app_logger.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger."""
    return logging.getLogger(name)
