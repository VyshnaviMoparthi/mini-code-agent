"""Inventory planning helpers."""


def reorder_quantity(
    on_hand: int, daily_demand: float, lead_time_days: int, safety_stock: int
) -> int:
    """Return how many units to order now.

    We need enough stock to cover demand during the supplier lead time plus the
    safety stock. Order the shortfall: (daily_demand * lead_time_days + safety_stock)
    minus what is on hand, and never a negative amount.
    """
    raise NotImplementedError
