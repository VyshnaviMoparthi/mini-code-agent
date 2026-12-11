from inventory import reorder_quantity


def test_orders_the_shortfall():
    assert reorder_quantity(on_hand=20, daily_demand=10, lead_time_days=3, safety_stock=15) == 25


def test_no_order_when_enough_stock():
    assert reorder_quantity(on_hand=100, daily_demand=10, lead_time_days=3, safety_stock=15) == 0
