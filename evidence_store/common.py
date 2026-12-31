"""Small functions shared by the evidence store scripts. No project imports, so this file also works alone on Colab."""
import json
import re
import unicodedata
from pathlib import Path

MODEL_NAME = "BAAI/bge-m3"
VECTOR_SIZE = 1024
MAX_TOKENS = 512            # how much of an article the model reads: the headline and the first part

ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")
TOKEN = re.compile("[0-9]+|[a-z]+|[\u0D80-\u0DFF]+|[\u0B80-\u0BFF]+")      # numbers, English, Sinhala, Tamil


def tidy(text):
    """For text that people and models read. Keeps the joiner U+200D, because Sinhala letters such as ක්‍රි need it."""
    text = unicodedata.normalize("NFC", str(text or "").replace("\u200b", "").replace("\u200c", "").replace("\u2060", "").replace("\ufeff", ""))
    return re.sub(r"\s+", " ", text).strip()


def clean(text):
    """For comparing texts only: also drops the joiner, because publishers use it differently."""
    text = ZERO_WIDTH.sub("", unicodedata.normalize("NFC", str(text or "")))
    return re.sub(r"\s+", " ", text).strip()


def words(text):
    """Words for keyword search. '158ක්' becomes '158' and 'ක', so a number is found with or without its ending."""
    text = re.sub(r"(?<=\d),(?=\d{3})", "", clean(text).lower())            # 6,151 -> 6151
    text = text.replace("\u0DD6", "\u0DD4").replace("\u0DCA", "")          # ජූලි / ජුලි, and a missing hal sign
    return TOKEN.findall(text)


def read_info(folder):
    path = Path(folder) / "info.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def load_encoder():
    """BGE-M3. Uses the GPU when there is one."""
    import torch
    from sentence_transformers import SentenceTransformer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(MODEL_NAME, device=device)
    model.max_seq_length = MAX_TOKENS
    if device == "cuda":
        model.half()
    print(f"{MODEL_NAME} is ready on {device}.")

    def encode(texts, batch_size=64):
        return model.encode(texts, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True,
                            show_progress_bar=False)
    return encode
