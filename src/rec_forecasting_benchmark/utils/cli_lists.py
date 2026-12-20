"""List flags of the entry points: every list flag accepts its items space separated, comma separated or both
(`--arms a b`, `--arms a,b` and `--arms a,b c` are the same list)."""


def split_list(values) -> list[str] | None:
    """The items of a list flag: each token split at commas, blanks dropped; None stays None"""
    if values is None:
        return None
    if isinstance(values, str):
        values = [values]
    return [item.strip() for token in values for item in str(token).split(",") if item.strip()]


def joined_list(values) -> str | None:
    """`split_list` as one comma separated string, for code that reads the flag as such; None stays None"""
    items = split_list(values)
    return None if items is None else ",".join(items)


def check_choices(flag: str, items: list[str] | None, choices) -> list[str] | None:
    """Refuse an item outside `choices` (checked after splitting, so `a,b` is checked item by item)"""
    unknown = [item for item in items or [] if item not in choices]
    if unknown:
        raise SystemExit(f"{flag}: {unknown} not among {list(choices)}")
    return items
