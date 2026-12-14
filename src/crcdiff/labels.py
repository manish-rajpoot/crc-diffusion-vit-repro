"""Label mapping. Class index = position in the configured class list (never inferred from folder order)."""
from __future__ import annotations

from pathlib import PurePosixPath


class UnknownClassError(KeyError):
    pass


def class_to_index(classes) -> dict:
    classes = list(classes)
    if len(set(classes)) != len(classes):
        raise ValueError(f"duplicate class names: {classes}")
    return {c: i for i, c in enumerate(classes)}


def canonical_class(name: str, classes, aliases=None) -> str:
    """Map a folder/zip name to a configured class name (exact match after alias lookup)."""
    name = (aliases or {}).get(name, name)
    if name not in classes:
        raise UnknownClassError(f"'{name}' is not in configured classes {list(classes)} (add a class_aliases entry?)")
    return name


def class_of_member(member: str, classes, aliases=None, class_hint: str | None = None) -> str:
    """Class of a zip member.

    per-class zips pass ``class_hint`` (the zip's class); otherwise the class is the
    name of the member's parent folder. If both are available they must agree.
    """
    parts = PurePosixPath(member).parts
    parent = parts[-2] if len(parts) >= 2 else None
    from_dir = None
    if parent is not None:
        try:
            from_dir = canonical_class(parent, classes, aliases)
        except UnknownClassError:
            if class_hint is None:
                raise
    if class_hint is not None:
        hint = canonical_class(class_hint, classes, aliases)
        if from_dir is not None and from_dir != hint:
            raise UnknownClassError(f"member '{member}' sits in folder '{parent}' inside the '{hint}' zip")
        return hint
    if from_dir is None:
        raise UnknownClassError(f"cannot determine class of '{member}'")
    return from_dir
