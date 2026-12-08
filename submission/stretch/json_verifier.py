"""Bonus S3: Strict JSON verifier for net_quantity integer outputs."""

import json
import re

_C0_INT_RE = re.compile(r"0|-?[1-9][0-9]*", re.ASCII)


def _no_duplicate_keys_hook(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject duplicate keys at any nesting level of a JSON object."""
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Khóa JSON bị trùng: {key!r}")
        obj[key] = value
    return obj


def _strict_parse_int(raw: str) -> int:
    """Reject non-canonical integer tokens (such as '-0' or oversized digits)."""
    if _C0_INT_RE.fullmatch(raw) is None:
        raise ValueError(f"Số nguyên JSON không chuẩn C0: {raw!r}")
    return int(raw)


def _reject_constant(token: str) -> None:
    """Reject non-standard JSON constants (NaN, Infinity, -Infinity)."""
    raise ValueError(f"Hằng số JSON không hợp lệ: {token!r}")


def parse_json_net_quantity(text: str, *, allow_extra_keys: bool = False) -> int | None:
    """Parse a strict JSON object containing an integer `net_quantity` field.

    Rejects duplicate keys (at any level), booleans (`true`/`false`), floats,
    strings, nulls, `-0`, non-standard JSON constants, surrounding prose or
    markdown fences, non-object JSON payloads, and (by default) extra keys.
    """
    if not isinstance(text, str):
        return None
    raw = text.strip()
    if not raw:
        return None
    try:
        payload = json.loads(
            raw,
            object_pairs_hook=_no_duplicate_keys_hook,
            parse_int=_strict_parse_int,
            parse_constant=_reject_constant,
        )
    except (ValueError, json.JSONDecodeError):
        return None

    if type(payload) is not dict or "net_quantity" not in payload:
        return None
    if not allow_extra_keys and len(payload) != 1:
        return None

    value = payload["net_quantity"]
    # Strictly reject bool even though isinstance(True, int) is True in Python.
    if type(value) is not int:
        return None
    return value


def verify_json_net_quantity(
    text: str,
    answer: str,
    truncated: bool = False,
    *,
    allow_extra_keys: bool = False,
) -> float:
    """Return 1.0 iff `text` is a valid JSON contract matching canonical `answer`."""
    if not isinstance(text, str) or not isinstance(answer, str) or type(truncated) is not bool:
        return 0.0
    if truncated or _C0_INT_RE.fullmatch(answer) is None:
        return 0.0
    value = parse_json_net_quantity(text, allow_extra_keys=allow_extra_keys)
    if value is None:
        return 0.0
    try:
        return 1.0 if str(value) == answer else 0.0
    except ValueError:
        return 0.0
