import logging
import sys


def setup_logging(debug: bool = False) -> None:
    """Configure root console logging for the application.

    Args:
        debug: Enable DEBUG level logging when True; otherwise use INFO.
    """
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )

    # Keep third-party HTTP transport logs quiet so application logs stay readable.
    for logger_name in ("httpx", "httpcore", "httpx2", "httpcore2"):
        logging.getLogger(logger_name).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger instance."""
    return logging.getLogger(name)


__all__ = ["get_logger", "setup_logging"]
