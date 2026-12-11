# Logging

## Use the logging module, not print

Library and service code must never call `print`. Create a module logger with
`logger = logging.getLogger(__name__)` at the top of the file and log through it.
`print` output is lost in production and cannot be filtered by level.

## Levels

Use `debug` for detail useful while developing, `info` for normal business events,
`warning` for something unexpected that the code handled, and `error` when an
operation failed. Use `logger.exception` inside an `except` block to keep the traceback.

## What not to log

Never log passwords, API keys, tokens or full customer records.
