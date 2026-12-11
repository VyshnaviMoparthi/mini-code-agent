from pagination import page_count, paginate


def test_all_pages_cover_items_exactly_once():
    items = [str(i) for i in range(23)]
    pages = [paginate(items, p, 5) for p in range(1, page_count(len(items), 5) + 1)]
    assert [x for page in pages for x in page] == items


def test_page_count_rounds_up():
    assert page_count(23, 5) == 5
    assert page_count(20, 5) == 4
    assert page_count(0, 5) == 0


def test_page_past_the_end_is_empty():
    assert paginate(list("abc"), 3, 2) == []
