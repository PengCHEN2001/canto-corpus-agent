from unicodedata import normalize


def text_key(text: str) -> str:
    return normalize("NFC", text).strip()
