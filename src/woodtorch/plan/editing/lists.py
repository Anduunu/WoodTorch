# How to tell the entries in each list apart. Joins have no names, so use what they join.
_LABELS = {
    "boards": lambda entry: entry.get("name"),
    "cuts": lambda entry: entry.get("piece"),
    "parts": lambda entry: entry.get("name"),
    "joins": lambda entry: " to ".join(
        names if isinstance(names, str) else ", ".join(names) for names in (entry["a"], entry["b"])
    ),
}
PLAN_LISTS = tuple(_LABELS)
