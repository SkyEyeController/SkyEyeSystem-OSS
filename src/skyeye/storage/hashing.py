from __future__ import annotations

import hashlib
from typing import Iterable, Sequence


def sha256_hex(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def merkle_root_hex(leaves: Sequence[str]) -> str:
    if not leaves:
        return sha256_hex("empty")
    level = [sha256_hex(leaf) for leaf in leaves]
    while len(level) > 1:
        next_level = []
        for index in range(0, len(level), 2):
            left = level[index]
            right = level[index + 1] if index + 1 < len(level) else left
            next_level.append(sha256_hex(left + right))
        level = next_level
    return level[0]


def merkle_path_hex(leaves: Sequence[str], target_index: int) -> list[dict[str, str | int]]:
    if not leaves:
        return []
    if target_index < 0 or target_index >= len(leaves):
        raise IndexError("target_index out of range")
    level = [sha256_hex(leaf) for leaf in leaves]
    index = target_index
    path: list[dict[str, str | int]] = []
    while len(level) > 1:
        if index % 2 == 0:
            sibling_index = index + 1 if index + 1 < len(level) else index
            sibling_side = "right"
        else:
            sibling_index = index - 1
            sibling_side = "left"
        path.append(
            {
                "sibling_hash": level[sibling_index],
                "sibling_side": sibling_side,
                "level_size": len(level),
            }
        )
        next_level = []
        for offset in range(0, len(level), 2):
            left = level[offset]
            right = level[offset + 1] if offset + 1 < len(level) else left
            next_level.append(sha256_hex(left + right))
        level = next_level
        index //= 2
    return path


def verify_merkle_path_hex(leaf: str, path: Sequence[dict[str, str | int]], expected_root: str) -> bool:
    current = sha256_hex(leaf)
    for step in path:
        sibling_hash = str(step["sibling_hash"])
        if step["sibling_side"] == "left":
            current = sha256_hex(sibling_hash + current)
        else:
            current = sha256_hex(current + sibling_hash)
    return current == expected_root


def stable_dict_digest(items: Iterable[tuple[str, str]]) -> str:
    return merkle_root_hex([f"{key}:{value}" for key, value in sorted(items)])
