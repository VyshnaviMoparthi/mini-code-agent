# Python Style

## Types and docstrings

All public functions have type hints on every parameter and the return value, and a
one-line docstring that says what the function returns.

## Naming

Functions and variables use `snake_case`, classes use `PascalCase`, constants use
`UPPER_CASE`. Avoid abbreviations except well-known ones (`id`, `url`, `qty`).

## Validation

Validate inputs at the top of a function and raise a specific `AppError` subclass with
a clear message when they are wrong. Negative quantities, empty identifiers and
out-of-range pages are invalid input, not something to silently fix.

## Numbers

Quantities of physical items are whole numbers. When a formula gives a fraction of an
item, round **up** with `math.ceil`, because we cannot order half a pallet.
