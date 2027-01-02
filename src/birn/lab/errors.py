"""Errors that say what is wrong, where, and how to fix it."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

__all__ = ["DomainError", "Issue", "LabError", "SpecError"]


@dataclass(frozen=True)
class Issue:
    """One problem in an architecture: where it is, what was given, what is accepted."""

    path: str
    value: Any
    expected: str
    fix: str = ""

    def __str__(self) -> str:
        shown = repr(self.value)
        shown = shown if len(shown) <= 60 else shown[:57] + "..."
        text = f"{self.path}: got {shown}; expected {self.expected}."
        return f"{text} {self.fix}" if self.fix else text


class LabError(ValueError):
    """Base class of the errors raised by :mod:`birn.lab`. ``code`` is machine readable."""

    code = "error"


class SpecError(LabError):
    """The architecture is not valid. ``issues`` lists every problem that was found."""

    code = "invalid_spec"

    def __init__(self, issues: Iterable[Issue]):
        self.issues = tuple(issues)
        lines = "\n".join(f"  - {issue}" for issue in self.issues)
        count = len(self.issues)
        super().__init__(f"invalid architecture ({count} problem{'s' * (count != 1)}):\n{lines}")


class DomainError(LabError):
    """A valid architecture received a value outside the domain of one of its units."""

    code = "out_of_domain"
