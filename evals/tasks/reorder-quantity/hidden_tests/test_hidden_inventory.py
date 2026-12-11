import pytest

from errors import AppError, InventoryError
from inventory import reorder_quantity


def test_fractional_demand_rounds_up():
    # 2.5 * 3 + 0 - 0 = 7.5 -> 8 (handbook: round physical items up)
    assert reorder_quantity(on_hand=0, daily_demand=2.5, lead_time_days=3, safety_stock=0) == 8


@pytest.mark.parametrize(
    "kwargs",
    [
        {"on_hand": -1, "daily_demand": 1, "lead_time_days": 1, "safety_stock": 0},
        {"on_hand": 0, "daily_demand": -1, "lead_time_days": 1, "safety_stock": 0},
        {"on_hand": 0, "daily_demand": 1, "lead_time_days": -1, "safety_stock": 0},
        {"on_hand": 0, "daily_demand": 1, "lead_time_days": 1, "safety_stock": -5},
    ],
)
def test_negative_inputs_raise_app_error(kwargs):
    with pytest.raises(InventoryError):
        reorder_quantity(**kwargs)
    assert issubclass(InventoryError, AppError)


def test_returns_int():
    assert isinstance(reorder_quantity(0, 1.0, 1, 0), int)
