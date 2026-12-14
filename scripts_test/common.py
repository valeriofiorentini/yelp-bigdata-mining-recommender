import sys

from loguru import logger


def setup_logging() -> None:
    """log in console con lo stesso formato dei notebook."""
    logger.remove()
    logger.add(sys.stderr, format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {message}")
