"""
logger.py — Centralized Logging Setup
======================================

CONCEPT:
    Python's logging module has 5 levels (just like Log4j):
        DEBUG < INFO < WARNING < ERROR < CRITICAL

    We create ONE configured logger here. Every other module
    imports this and calls get_logger(__name__) — exactly like
    how Java's LoggerFactory.getLogger(ClassName.class) works.

ARCHITECTURE:
    app.py / any module
        ↓ imports
    logger.py (this file)
        ↓ writes to
    ┌──────────────────┐
    │  Console Handler │  ← Shows colored output in terminal
    │  File Handler    │  ← Persists to logs/app.log
    └──────────────────┘

JAVA ANALOGY:
    This is your logback.xml + LoggerFactory combined.
    One place to configure, everywhere to use.

INTERVIEW TIP:
    "Why centralized logging?"
    → Consistency: every module uses the same format
    → Separation of concerns: business logic ≠ logging config
    → Easy to swap to cloud logging (e.g. Google Cloud Logging)
      by changing ONE file
"""

import logging
import os
from logging.handlers import RotatingFileHandler

# Ensure logs directory exists
# os.makedirs is like Files.createDirectories() in Java NIO
os.makedirs("logs", exist_ok=True)

# ──────────────────────────────────────────────
# Log Format
# ──────────────────────────────────────────────
# %(asctime)s   → timestamp
# %(name)s      → module name (like class name in Java)
# %(levelname)s → INFO / ERROR / DEBUG
# %(message)s   → the actual log message
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str) -> logging.Logger:
    """
    Factory function to get a named logger.

    Usage in any module:
        from src.logger import get_logger
        logger = get_logger(__name__)
        logger.info("PDF loaded successfully")

    Java equivalent:
        private static final Logger logger =
            LoggerFactory.getLogger(MyClass.class);

    Args:
        name: Module name, pass __name__ always.
              This creates a logger hierarchy like:
              src.loader → src.chunker → src.embedder

    Returns:
        Configured Logger instance
    """

    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers if called multiple times
    # (Common Python gotcha — Java doesn't have this issue
    #  because loggers are singletons by class)
    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    # ── Handler 1: Console (StreamHandler) ──
    # Like a ConsoleAppender in Log4j
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)   # INFO+ goes to console
    console_handler.setFormatter(formatter)

    # ── Handler 2: Rotating File (RotatingFileHandler) ──
    # Like a RollingFileAppender in Log4j
    # maxBytes=5MB, backupCount=3 means we keep last 3 log files
    # This prevents your disk from filling up — production essential!
    file_handler = RotatingFileHandler(
        filename="logs/app.log",
        maxBytes=5 * 1024 * 1024,  # 5 MB
        backupCount=3,
        encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)     # DEBUG+ goes to file
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger


# ──────────────────────────────────────────────
# Module-level logger for this file itself
# (Used if logger.py itself needs to log anything)
# ──────────────────────────────────────────────
_logger = get_logger(__name__)
_logger.debug("Logger module initialized.")
