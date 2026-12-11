# Testing

## Every change has a test

Bug fixes add a test that fails before the fix. New functions get tests for the
normal case, edge cases and invalid input.

## Never edit tests to make them pass

If a test looks wrong, explain why in the pull request instead of changing it. Agents
and humans may not weaken or delete existing tests.

## Running tests

Run `pytest -q` from the project root. The suite must pass before review.
