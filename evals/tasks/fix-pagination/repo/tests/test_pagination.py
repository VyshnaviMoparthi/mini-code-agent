from pagination import paginate


def test_first_page():
    assert paginate(list("abcde"), 1, 2) == ["a", "b"]


def test_second_page_does_not_overlap():
    assert paginate(list("abcde"), 2, 2) == ["c", "d"]
