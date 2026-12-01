import re
import html


def clean_text(text: str) -> str:
    text = html.unescape(text).lower()
    text = re.sub(r'https?://\S+|www\.\S+', ' URL ', text)
    text = re.sub(r'@[\w]+', ' USER ', text)
    text = re.sub(r'#(\w+)', r'\1', text)
    return re.sub(r'\s+', ' ', text).strip()
