"""Treat multiple spellings of an identifier as one block, never as model features."""

import re
import unicodedata
from decimal import Decimal, InvalidOperation

import pandas as pd

_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?")


def group_key(raw):
    """Return one conservative comparison key. Do not round via float or drop punctuation."""
    if pd.isna(raw):
        return None
    text = unicodedata.normalize("NFKC", str(raw)).strip().casefold()
    if not text:
        return None
    if _NUMBER.fullmatch(text):
        try:
            return Decimal(text)
        except InvalidOperation:
            pass
    return text


def group_labels(values):
    # Keep strings, exact decimals and nulls distinct. No implicit numeric dtype conversion.
    return pd.Series((group_key(value) for value in values), index=values.index, dtype=object)
