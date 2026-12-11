"""Inventory planning helpers."""

import math

from errors import InventoryError


def reorder_quantity(
    on_hand: int, daily_demand: float, lead_time_days: int, safety_stock: int
) -> int:
    """Return how many units to order now.

    We need enough stock to cover demand during the supplier lead time plus the
    safety stock. Order the shortfall: (daily_demand * lead_time_days + safety_stock)
    minus what is on hand, and never a negative amount.
    """
    for name, value in {
        "on_hand": on_hand,
        "daily_demand": daily_demand,
        "lead_time_days": lead_time_days,
        "safety_stock": safety_stock,
    }.items():
        if value < 0:
            raise InventoryError(f"{name} must not be negative, got {value}")
    needed = daily_demand * lead_time_days + safety_stock
    return max(0, math.ceil(needed - on_hand))
