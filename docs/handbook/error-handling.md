# Error Handling

## Use the shared exception hierarchy

Every error our code raises on purpose must subclass `AppError` from `errors.py`.
Create a specific subclass per failure, for example `ConfigError(AppError)` or
`InventoryError(AppError)`. Callers catch `AppError` at the boundary, so a plain
`Exception` or `ValueError` escapes our handlers and crashes the service.

## Never swallow errors

Never write a bare `except:` or `except Exception: pass`. Catch the narrowest
exception you expect, add context, and re-raise with `raise NewError(...) from exc`
so the original traceback is kept.

## Error messages

Messages say what failed and the value involved, for example
`ConfigError("config file not found: settings.toml")`. Do not include secrets.
