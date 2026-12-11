"""Split result lists into pages."""


def paginate(items: list[str], page: int, size: int) -> list[str]:
    """Return the items on a 1-based page."""
    start = (page - 1) * size - 1 if page > 1 else 0
    end = start + size
    return items[start:end]


def page_count(total: int, size: int) -> int:
    """Return how many pages are needed for `total` items."""
    return total // size
