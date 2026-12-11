"""Shared exception hierarchy."""


class AppError(Exception):
    """Base class for every error the application raises on purpose."""


class ConfigError(AppError):
    """The configuration file is missing or invalid."""
