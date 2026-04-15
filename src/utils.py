import re

def clean_text(text: str) -> str:
    if text is None:
        return ""
    text = str(text).lower()
    text = text.replace("|||", " ")
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
