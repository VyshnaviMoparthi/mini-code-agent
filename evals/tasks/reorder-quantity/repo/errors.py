"""Shared exception hierarchy."""


class AppError(Exception):
    """Base class for every error the application raises on purpose."""


class InventoryError(AppError):
    """Invalid inventory input."""
