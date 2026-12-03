import re


def transform(text: str, pattern: re.Pattern, mode: str = "delete") -> str:
    if mode == "normal":
        return text
    if mode == "placeholder":
        return pattern.sub("<KW>", text)
    if mode == "delete":
        while True:
            matches = list(pattern.finditer(text))
            if not matches:
                return text
            if any(match.start() == match.end() for match in matches):
                raise ValueError("Deletion pattern matched an empty span")
            updated = pattern.sub(" ", text)
            if updated == text:
                raise ValueError("Deletion pattern cannot remove a residual match")
            text = updated
    raise ValueError(f"Unknown mode: {mode}")


def keyword_features(text: str, pattern: re.Pattern) -> tuple[int, int]:
    count = sum(1 for _ in pattern.finditer(text))
    return int(count > 0), count
