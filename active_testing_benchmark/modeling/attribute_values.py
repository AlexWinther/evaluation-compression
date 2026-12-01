"""How a protected attribute's value in the FairVision metadata becomes a reporting group.

This module needs no PyTorch, so both data loading and reporting can use one definition.
"""


def attribute_value(value: object) -> str:
    """The text of a protected attribute value, with null-like values as 'unknown'.

    Surrounding spaces are removed, and an empty value or one that reads as NaN, None or
    null becomes 'unknown'.
    """
    text = str(value).strip()
    return "unknown" if not text or text.lower() in {"nan", "none", "null"} else text
