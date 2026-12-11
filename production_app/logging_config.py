# logging_config.py
# Configure Python logging once; provide reusable loggers and consistent log levels.


import logging


def configure_logging(level: str) -> None:
    """Configure logging for the application."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
