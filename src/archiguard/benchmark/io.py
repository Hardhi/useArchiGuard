"""Deterministic JSON/JSONL I/O and target-blind top-level parsing."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Mapping, Sequence, Tuple


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def sha256_value(value: Any) -> str:
    text = value if isinstance(value, str) else canonical_json(value)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON object required: {path}")
    return value


def read_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise TypeError(f"JSON object required at {path}:{line_number}")
            yield value


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True))
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(canonical_json(dict(row)) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _skip_ws(text: str, position: int) -> int:
    while position < len(text) and text[position] in " \t\r\n":
        position += 1
    return position


def _skip_string(text: str, position: int) -> int:
    if position >= len(text) or text[position] != '"':
        raise ValueError("JSON string expected")
    position += 1
    while position < len(text):
        character = text[position]
        if character == "\\":
            position += 2
            continue
        position += 1
        if character == '"':
            return position
    raise ValueError("unterminated JSON string")


def _skip_value(text: str, position: int) -> int:
    """Skip one JSON value without constructing its Python representation."""

    position = _skip_ws(text, position)
    if position >= len(text):
        raise ValueError("JSON value expected")
    if text[position] == '"':
        return _skip_string(text, position)
    if text[position] in "[{":
        opening = text[position]
        closing = "]" if opening == "[" else "}"
        stack = [closing]
        position += 1
        while position < len(text) and stack:
            character = text[position]
            if character == '"':
                position = _skip_string(text, position)
                continue
            if character == "[":
                stack.append("]")
            elif character == "{":
                stack.append("}")
            elif character in "]}":
                if character != stack[-1]:
                    raise ValueError("mismatched JSON container")
                stack.pop()
            position += 1
        if stack:
            raise ValueError("unterminated JSON container")
        return position

    start = position
    while position < len(text) and text[position] not in ",}":
        position += 1
    if not text[start:position].strip():
        raise ValueError("empty JSON value")
    return position


def selective_top_level_json(
    text: str,
    allowed_fields: Sequence[str],
) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """Decode only allowlisted top-level values and lexically skip all others."""

    decoder = json.JSONDecoder()
    allowed = set(allowed_fields)
    decoded: Dict[str, Any] = {}
    counts: Dict[str, int] = {}
    position = _skip_ws(text, 0)
    if position >= len(text) or text[position] != "{":
        raise ValueError("top-level JSON object required")
    position += 1

    while True:
        position = _skip_ws(text, position)
        if position < len(text) and text[position] == "}":
            position += 1
            break
        key, position = decoder.raw_decode(text, position)
        if not isinstance(key, str):
            raise ValueError("JSON object key must be a string")
        position = _skip_ws(text, position)
        if position >= len(text) or text[position] != ":":
            raise ValueError("missing JSON object colon")
        position = _skip_ws(text, position + 1)
        if key in allowed:
            value, position = decoder.raw_decode(text, position)
            decoded[key] = value
            counts[key] = counts.get(key, 0) + 1
        else:
            position = _skip_value(text, position)
        position = _skip_ws(text, position)
        if position < len(text) and text[position] == ",":
            position += 1
            continue
        if position < len(text) and text[position] == "}":
            position += 1
            break
        raise ValueError("invalid JSON object separator")

    if text[position:].strip():
        raise ValueError("trailing content after JSON object")
    return decoded, counts


def iter_selected_jsonl(
    path: Path,
    allowed_fields: Sequence[str],
) -> Iterator[Tuple[int, Dict[str, Any], Dict[str, int]]]:
    row_index = -1
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row_index += 1
            try:
                values, counts = selective_top_level_json(line, allowed_fields)
            except Exception as error:
                raise ValueError(f"invalid JSON at {path}:{line_number}") from error
            yield row_index, values, counts


__all__ = [
    "canonical_json",
    "iter_selected_jsonl",
    "read_json",
    "read_jsonl",
    "selective_top_level_json",
    "sha256_file",
    "sha256_value",
    "write_json",
    "write_jsonl",
]
