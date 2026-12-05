from collections.abc import Sequence


class SettingsError(ValueError):
    """Base exception for settings-related errors."""

    def __init__(
        self,
        *args: object,
        issues: Sequence[tuple[str | None, str]] | None = None,
    ) -> None:
        super().__init__(*args)
        #: Redacted validation diagnostics as ``(field, kind)`` pairs, one per
        #: underlying validation error, kept in the original error order. ``field``
        #: is the resolved top-level field name or ``None`` when it cannot be
        #: resolved; ``kind`` is ``'missing'`` or ``'invalid'``.
        self.issues: list[tuple[str | None, str]] = list(issues) if issues is not None else []
