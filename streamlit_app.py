"""
Mera AI v3 (single file) - personal AI chat tool.

Sab kuch ek hi file me: documents (RAG), awaaz (Sarvam), chat history, streaming.
Isliye phone se GitHub par upload karna aasan hai - sirf 2 files.

Chalane ke liye:
    streamlit run streamlit_app.py

Keys: .env file me, sidebar me, ya Streamlit Cloud ke Secrets me:
    GEMINI_API_KEY = "..."
    SARVAM_API_KEY = "..."
"""

from __future__ import annotations

import array
import base64
import hashlib
import io
import json
import os
import sqlite3
import sys
import time
import uuid
import wave
from pathlib import Path

import numpy as np
import requests
import streamlit as st
from dotenv import load_dotenv

# =====================================================================
# SARVAM VOICE
# =====================================================================

"""
Sarvam voice helpers — sunna (speech-to-text) aur bolna (text-to-speech).

Sarvam API key chahiye: https://dashboard.sarvam.ai (API keys section).
Is module me sirf API calls hain, UI nahi — isliye isko alag file me rakha hai
taaki bina app khole test kiya ja sake.
"""




SARVAM_BASE = "https://api.sarvam.ai"

voice_STT_MODEL = "saaras:v4"
voice_TTS_MODEL = "bulbul:v3"
voice_DEFAULT_SPEAKER = "shubh"

# REST STT ki hard limit 30 second hai, isliye 25 second ke tukdon me todte hain.
voice_CHUNK_SECONDS = 25.0
voice_MAX_TTS_CHARS = 2000  # API limit 2500, thoda margin

# bulbul:v3 in 11 languages ko support karta hai
voice_TTS_LANGUAGES = {
    "hi-IN": "Hindi",
    "en-IN": "English (India)",
    "bn-IN": "Bengali",
    "gu-IN": "Gujarati",
    "kn-IN": "Kannada",
    "ml-IN": "Malayalam",
    "mr-IN": "Marathi",
    "od-IN": "Odia",
    "pa-IN": "Punjabi",
    "ta-IN": "Tamil",
    "te-IN": "Telugu",
}


class voice_voice_VoiceError(RuntimeError):
    """Sarvam ki taraf se aayi galti, seedha UI me dikhane layak message ke saath."""


def _headers(api_key: str) -> dict:
    key = (api_key or "").strip()
    return {"api-subscription-key": key} if key else {}


def _error(resp: requests.Response, what: str) -> VoiceError:
    try:
        body = resp.json()
        err = body.get("error") if isinstance(body, dict) else None
        err = err if isinstance(err, dict) else {}
    except ValueError:
        err = {}
    code = err.get("code") or ""
    msg = err.get("message") or resp.text[:400]
    rid = err.get("request_id")
    text = f"Sarvam {what} error {resp.status_code}" + (f" ({code})" if code else "") + f": {msg}"
    if rid:
        text += f" [request_id {rid}]"
    if resp.status_code == 403:
        text += " — API key check karo (dashboard.sarvam.ai)."
    elif resp.status_code == 402:
        text += " — account me credits khatam hain."
    elif resp.status_code == 429:
        text += " — rate limit, thodi der baad try karo."
    return voice_VoiceError(text)


def _request(method: str, path: str, api_key: str, *, json_body=None, files=None, data=None,
             timeout: float = 120) -> requests.Response:
    """Sarvam ko call karo; 429/5xx par do baar retry. Fail par VoiceError."""
    url = SARVAM_BASE + path
    last: Exception | None = None
    for attempt in range(3):
        if files:  # retry se pehle file handle rewind
            for item in files.values():
                handle = item[1] if isinstance(item, tuple) else item
                if hasattr(handle, "seek"):
                    handle.seek(0)
        try:
            resp = requests.request(method, url, headers=_headers(api_key),
                                    json=json_body, files=files, data=data, timeout=timeout)
        except requests.RequestException as e:
            last = voice_VoiceError(f"Sarvam tak nahi pahunch paya ({url}): {e}")
            time.sleep(1.5 * (attempt + 1))
            continue
        if resp.status_code < 300:
            return resp
        if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
            time.sleep(1.5 * (attempt + 1))
            continue
        raise _error(resp, path.strip("/").split("/")[0])
    raise last or voice_VoiceError("Sarvam call fail ho gaya")


# ------------------------------------------------------------------ STT
def _split_wav(data: bytes, max_seconds: float = voice_CHUNK_SECONDS) -> list[bytes]:
    """WAV ko chhote tukdon me todo (mono int16 me convert karke).

    Jo bhi parse na ho, use jaisa hai waisa hi bhej dete hain.
    """
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            nch, sw, rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
            raw = w.readframes(w.getnframes())
    except (wave.Error, EOFError):
        return [data]

    if sw != 2 or rate <= 0 or not raw:
        return [data]

    samples = array.array("h")
    samples.frombytes(raw)
    if sys.byteorder == "big":
        samples.byteswap()
    if nch > 1:
        samples = array.array("h", samples[::nch])

    if len(samples) / rate <= max_seconds:
        return [data]

    step = int(rate * max_seconds)
    chunks = []
    for i in range(0, len(samples), step):
        seg = samples[i:i + step]
        buf = io.BytesIO()
        with wave.open(buf, "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(rate)
            out.writeframes(seg.tobytes())
        chunks.append(buf.getvalue())
    return chunks


def voice_transcribe(audio_bytes: bytes, api_key: str, language_code: str = "unknown",
               mode: str = "transcribe") -> dict:
    """Audio → text. {"transcript": str, "language_code": str, "chunks": int}"""
    if not audio_bytes:
        raise voice_VoiceError("Recording khali hai — dobara bol ke dekho.")

    parts = _split_wav(audio_bytes)
    texts, detected = [], ""
    for part in parts:
        data = {"model": voice_STT_MODEL, "mode": mode}
        if language_code and language_code != "unknown":
            data["language_code"] = language_code
        resp = _request("POST", "/speech-to-text", api_key,
                        files={"file": ("audio.wav", part, "audio/wav")}, data=data)
        body = resp.json()
        texts.append((body.get("transcript") or "").strip())
        if not detected:
            detected = body.get("language_code") or ""

    transcript = " ".join(t for t in texts if t).strip()
    if not transcript:
        raise voice_VoiceError("Audio me baat samajh nahi aayi (khaali ya shor). Dobara try karo.")
    return {"transcript": transcript, "language_code": detected, "chunks": len(parts)}


# ------------------------------------------------------------------ TTS
def _split_text(text: str, limit: int = voice_MAX_TTS_CHARS) -> list[str]:
    """Text ko sentence ke kinaron se todo, limit se chhote tukdon me."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return [text] if text else []

    pieces, buf = [], ""
    for sentence in text.replace("।", ". ").replace("|", ". ").split(". "):
        sentence = sentence.strip()
        if not sentence:
            continue
        sentence += ". "
        if len(buf) + len(sentence) > limit:
            if buf:
                pieces.append(buf.strip())
            while len(sentence) > limit:  # bahut lamba single sentence
                pieces.append(sentence[:limit].strip())
                sentence = sentence[limit:]
            buf = sentence
        else:
            buf += sentence
    if buf.strip():
        pieces.append(buf.strip())
    return pieces


def voice_speak(text: str, api_key: str, language_code: str = "hi-IN",
          speaker: str = voice_DEFAULT_SPEAKER, model: str = voice_TTS_MODEL,
          pace: float = 1.0) -> bytes:
    """Text → mp3 bytes. Text ke andar markdown hata kar bolta hai."""
    clean = _strip_markdown(text)
    if not clean:
        raise voice_VoiceError("Bolne ke liye text khali hai.")
    if language_code not in voice_TTS_LANGUAGES:
        raise voice_VoiceError(f"Yeh language voice ke liye support nahi: {language_code}")

    audio = b""
    for chunk in _split_text(clean):
        body = {
            "text": chunk,
            "language_code": language_code,
            "model": model,
            "speaker": speaker,
            "pace": pace,
            "output_audio_codec": "mp3",
            "speech_sample_rate": 22050,
        }
        resp = _request("POST", "/text-to-speech", api_key, json_body=body, timeout=180)
        data = resp.json()
        for b64 in data.get("audios") or []:
            audio += base64.b64decode(b64)
    if not audio:
        raise voice_VoiceError("Sarvam ne khali audio bheja.")
    return audio


def _strip_markdown(text: str) -> str:
    """Bold/heading/code jaise markdown chinno ko hata do, warna TTS unhe bolta hai."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("```"):
            continue
        for token in ("**", "__", "`", "#", "*"):
            line = line.replace(token, "")
        if line.startswith(("- ", "* ")):
            line = line[2:]
        out.append(line)
    return " ".join(out).strip()


# =====================================================================
# DOCUMENTS / RAG
# =====================================================================

"""
Documents se sawaal (RAG).

Kaam kaise karta hai:
  1. PDF/TXT/MD padho -> text
  2. Text ko ~1200 character ke tukdon (chunks) me todo
  3. Har tukda Gemini embedding se numbers me badlo
  4. Sawaal aane par sawaal ka embedding banao, cosine similarity se sabse
     milte-julte tukde nikalo, aur wahi AI ko context me do

Vector database ki zarurat nahi — personal use ke liye numpy ka brute-force
search kaafi tez hai (hazaaron chunks tak milliseconds).
"""




EMBED_MODEL = "gemini-embedding-001"
BATCH_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"

CHUNK_CHARS = 1200
OVERLAP = 200
EMBED_BATCH = 20

SUPPORTED = {".pdf", ".txt", ".md", ".markdown", ".csv"}


class RagError(RuntimeError):
    """Document ya embedding ki galti, seedha UI me dikhane layak."""


# ------------------------------------------------------------------ reading
def rag_read_document(name: str, data: bytes) -> str:
    """File ka poora text nikalo."""
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED:
        raise RagError(f"'{name}' ka type support nahi hai. PDF, TXT, MD, CSV chalta hai.")

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as e:
            raise RagError("PDF padhne ke liye pypdf chahiye: pip install pypdf") from e
        try:
            reader = PdfReader(io.BytesIO(data))
            pages = [(p.extract_text() or "") for p in reader.pages]
        except Exception as e:  # corrupt ya password-protected PDF
            raise RagError(f"'{name}' padhi nahi gayi: {e}") from e
        text = "\n\n".join(pages)
        if len(text.strip()) < 20:
            raise RagError(f"'{name}' me text nahi mila (shayad scanned pages hain).")
        return text

    return data.decode("utf-8", errors="replace")


def rag_chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = OVERLAP) -> list[str]:
    """Text ko overlapping tukdon me todo, sentence ke kinare par katne ki koshish."""
    text = " ".join(text.split())
    if not text:
        return []

    chunks, i = [], 0
    while i < len(text):
        piece = text[i:i + size]
        if i + size < len(text):  # beech me kat raha hai to sentence end dhoondo
            cuts = [piece.rfind(mark) for mark in (". ", "? ", "! ", "। ")]
            cut = max(cuts)
            if cut > size * 0.5:
                piece = piece[:cut + 1]
        piece = piece.strip()
        if piece:
            chunks.append(piece)
        if i + len(piece) >= len(text):  # text khatam — aage na badho
            break
        i += max(len(piece) - overlap, 1)
    return chunks


# ------------------------------------------------------------------ embeddings
def rag_embed_texts(api_key: str, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> np.ndarray:
    """Texts -> normalised vectors (n, dim). Gemini API use karta hai."""
    if not texts:
        return np.zeros((0, 1), dtype=np.float32)
    if not api_key.strip():
        raise RagError("Embeddings ke liye Gemini API key chahiye (sidebar me daalo).")

    url = BATCH_URL.format(model=EMBED_MODEL)
    vectors: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH):
        batch = texts[start:start + EMBED_BATCH]
        body = {"requests": [
            {"model": f"models/{EMBED_MODEL}",
             "content": {"parts": [{"text": t}]},
             "taskType": task_type}
            for t in batch
        ]}
        try:
            r = requests.post(url, params={"key": api_key}, json=body, timeout=120)
        except requests.RequestException as e:
            raise RagError(f"Embedding call fail: {e}") from e
        if r.status_code != 200:
            raise RagError(f"Embedding error {r.status_code}: {r.text[:400]}")
        data = r.json()
        embeddings = data.get("embeddings") or []
        if len(embeddings) != len(batch):
            raise RagError(f"Embedding response adhoora: {len(embeddings)}/{len(batch)}")
        vectors.extend(e["values"] for e in embeddings)

    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


# ------------------------------------------------------------------ index
class rag_Index:
    """Chunks + vectors + sources. Ek npz file me save hota hai."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.chunks: list[str] = []
        self.sources: list[str] = []
        self.vectors: np.ndarray | None = None

    # --- state
    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def files(self) -> list[str]:
        return sorted(set(self.sources))

    def add(self, source: str, chunks: list[str], vectors: np.ndarray) -> int:
        if len(chunks) != len(vectors):
            raise RagError("chunks aur vectors ki ginti alag hai.")
        self.chunks.extend(chunks)
        self.sources.extend([source] * len(chunks))
        self.vectors = vectors if self.vectors is None else np.vstack([self.vectors, vectors])
        return len(chunks)

    def remove_source(self, source: str) -> None:
        keep = [i for i, s in enumerate(self.sources) if s != source]
        self.chunks = [self.chunks[i] for i in keep]
        self.sources = [self.sources[i] for i in keep]
        self.vectors = None if self.vectors is None else self.vectors[keep]

    def clear(self) -> None:
        self.chunks, self.sources, self.vectors = [], [], None

    # --- disk
    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        vectors = self.vectors if self.vectors is not None else np.zeros((0, 1), dtype=np.float32)
        np.savez_compressed(
            self.path,
            vectors=vectors,
            meta=json.dumps({"chunks": self.chunks, "sources": self.sources}),
        )

    def load(self) -> "Index":
        if not self.path.is_file():
            return self
        try:
            with np.load(self.path, allow_pickle=False) as data:
                meta = json.loads(str(data["meta"]))
                vectors = data["vectors"]
            self.chunks = meta.get("chunks", [])
            self.sources = meta.get("sources", [])
            self.vectors = vectors if len(self.chunks) else None
        except Exception:  # purani/kharab file — chup-chaap khaali index
            self.clear()
        return self

    # --- search
    def search(self, query_vector: np.ndarray, k: int = 4) -> list[dict]:
        if self.vectors is None or not len(self.chunks) or k <= 0:
            return []
        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.vectors.shape[1]:
            raise RagError(
                "Index purane embedding model se bana hai. Documents dobara index karo."
            )
        scores = self.vectors @ q  # dono normalised hain, isliye dot = cosine
        top = np.argsort(scores)[::-1][:k]
        return [
            {"score": float(scores[i]), "text": self.chunks[i], "source": self.sources[i]}
            for i in top
        ]


def rag_build_context(hits: list[dict], max_chars: int = 6000) -> str:
    """Search results ko prompt ke liye ek text block me badlo."""
    parts, used = [], 0
    for i, hit in enumerate(hits, 1):
        block = f"[{i}] ({hit['source']})\n{hit['text']}"
        if used + len(block) > max_chars:
            break
        parts.append(block)
        used += len(block)
    return "\n\n".join(parts)


# =====================================================================
# CHAT HISTORY / SQLITE
# =====================================================================

"""
Chat history — SQLite me. App band karne ke baad bhi baatein bachi rehti hain.

Ek file: data/chat.db
  conversations(id, title, created, updated)
  messages(id, conv_id, role, content, created)
"""



SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id      TEXT PRIMARY KEY,
    title   TEXT NOT NULL,
    created REAL NOT NULL,
    updated REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    conv_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role    TEXT NOT NULL,
    content TEXT NOT NULL,
    created REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conv_id, id);
"""


def store_connect(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)
    con.commit()
    return con


def store_new_conversation(con: sqlite3.Connection, title: str = "Naya chat") -> str:
    conv_id = uuid.uuid4().hex[:12]
    now = time.time()
    con.execute("INSERT INTO conversations (id, title, created, updated) VALUES (?,?,?,?)",
                (conv_id, title.strip() or "Naya chat", now, now))
    con.commit()
    return conv_id


def store_add_message(con: sqlite3.Connection, conv_id: str, role: str, content: str) -> None:
    now = time.time()
    con.execute("INSERT INTO messages (conv_id, role, content, created) VALUES (?,?,?,?)",
                (conv_id, role, content, now))
    # pehle user message se chat ka title banao
    row = con.execute("SELECT title FROM conversations WHERE id = ?", (conv_id,)).fetchone()
    if row and row["title"] == "Naya chat" and role == "user":
        title = " ".join(content.split())[:48]
        con.execute("UPDATE conversations SET title = ? WHERE id = ?", (title, conv_id))
    con.execute("UPDATE conversations SET updated = ? WHERE id = ?", (now, conv_id))
    con.commit()


def store_messages(con: sqlite3.Connection, conv_id: str) -> list[dict]:
    rows = con.execute(
        "SELECT role, content FROM messages WHERE conv_id = ? ORDER BY id", (conv_id,)
    ).fetchall()
    return [{"role": r["role"], "content": r["content"]} for r in rows]


def store_list_conversations(con: sqlite3.Connection, limit: int = 50) -> list[dict]:
    rows = con.execute(
        "SELECT id, title, updated FROM conversations ORDER BY updated DESC LIMIT ?", (limit,)
    ).fetchall()
    return [{"id": r["id"], "title": r["title"], "updated": r["updated"]} for r in rows]


def store_delete_conversation(con: sqlite3.Connection, conv_id: str) -> None:
    con.execute("DELETE FROM messages WHERE conv_id = ?", (conv_id,))
    con.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
    con.commit()


def store_rename_conversation(con: sqlite3.Connection, conv_id: str, title: str) -> None:
    con.execute("UPDATE conversations SET title = ? WHERE id = ?", (title.strip()[:80], conv_id))
    con.commit()


# =====================================================================
# APP / UI
# =====================================================================

"""
Mera AI v3 - personal AI tool: documents, awaaz, aur yaaddasht.

    streamlit run app.py

Naya v3 me:
  - Apne PDF/TXT/MD documents par sawaal (RAG, Gemini embeddings + numpy search)
  - Chat history SQLite me save — app band karne ke baad bhi rahe
  - Jawab word-by-word stream hote hain
  - v2 wali awaaz (Sarvam STT + TTS) waise hi
"""




APP_VERSION = "3.0.0"

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models/{model}:{action}"
OLLAMA_URL = "{base}/api/chat"

DEFAULT_SYSTEM_PROMPT = (
    "Tum mera personal assistant ho. Chhote, seedhe jawab do. "
    "Agar kuch pata na ho to saaf bolo ki pata nahi, bana ke mat batao."
)

DOCS_INSTRUCTION = (
    "Neeche diye gaye documents ke hisson ke aadhar par jawab do. "
    "Agar jawab documents me nahi hai to saaf bolo 'documents me yeh nahi mila'. "
    "Jawab me [1], [2] jaise number lagao taaki pata chale kaun se hisse se aaya."
)

load_dotenv()

DATA_DIR = Path(os.getenv("MERAAI_DATA_DIR") or (Path(__file__).parent / "data"))

st.set_page_config(page_title="Mera AI", page_icon="AI", layout="wide")


# ---------------------------------------------------------------- resources
@st.cache_resource(show_spinner=False)
def get_index(path: str) -> rag_Index:
    return rag_Index(path).load()


@st.cache_resource(show_spinner=False)
def get_db(path: str):
    return store_connect(path)


index = get_index(str(DATA_DIR / "index.npz"))
con = get_db(str(DATA_DIR / "chat.db"))


# ---------------------------------------------------------------- LLM (stream)
def gemini_stream(api_key, model, system_prompt, messages, temperature):
    """Gemini se streaming jawab. Pehle next() par request jaati hai."""
    contents = []
    for m in messages:
        role = "user" if m["role"] == "user" else "model"
        contents.append({"role": role, "parts": [{"text": m["content"]}]})

    payload = {"contents": contents, "generationConfig": {"temperature": temperature}}
    if system_prompt.strip():
        payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}

    url = GEMINI_BASE.format(model=model, action="streamGenerateContent")
    try:
        r = requests.post(url, params={"key": api_key, "alt": "sse"}, json=payload,
                          stream=True, timeout=180)
    except requests.RequestException as e:
        raise RuntimeError(f"Gemini tak nahi pahunch paya: {e}") from e
    if r.status_code != 200:
        raise RuntimeError(f"Gemini error {r.status_code}: {r.text[:600]}")

    got = False
    for line in r.iter_lines(decode_unicode=True):
        if not line or not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            obj = json.loads(data)
        except ValueError:
            continue
        if obj.get("promptFeedback", {}).get("blockReason"):
            raise RuntimeError(f"Gemini ne block kiya: {obj['promptFeedback']['blockReason']}")
        for cand in obj.get("candidates") or []:
            for part in (cand.get("content") or {}).get("parts") or []:
                text = part.get("text")
                if text:
                    got = True
                    yield text
    if not got:
        raise RuntimeError("Gemini ne khali jawab diya (shayad safety filter).")


def ollama_stream(base_url, model, system_prompt, messages, temperature):
    """Local Ollama se streaming jawab."""
    chat = []
    if system_prompt.strip():
        chat.append({"role": "system", "content": system_prompt})
    chat.extend({"role": m["role"], "content": m["content"]} for m in messages)

    payload = {"model": model, "messages": chat, "stream": True,
               "options": {"temperature": temperature}}
    url = OLLAMA_URL.format(base=base_url.rstrip("/"))
    try:
        r = requests.post(url, json=payload, stream=True, timeout=300)
    except requests.RequestException as e:
        raise RuntimeError(
            f"Ollama se connect nahi hua ({url}). Check karo ki `ollama serve` chal raha hai. "
            f"Detail: {e}"
        ) from e
    if r.status_code != 200:
        raise RuntimeError(f"Ollama error {r.status_code}: {r.text[:600]}")

    got = False
    for line in r.iter_lines(decode_unicode=True):
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if obj.get("error"):
            raise RuntimeError(f"Ollama error: {obj['error']}")
        text = (obj.get("message") or {}).get("content")
        if text:
            got = True
            yield text
        if obj.get("done"):
            break
    if not got:
        raise RuntimeError("Ollama ne khali jawab diya.")


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Dimaag (LLM)")
    provider = st.radio("Engine", ["Gemini API (online)", "Ollama (local)"], horizontal=False)

    if provider.startswith("Gemini"):
        api_key = st.text_input("Gemini API key", value=os.getenv("GEMINI_API_KEY", ""),
                                type="password",
                                help="aistudio.google.com se free key. Ya .env me GEMINI_API_KEY.")
        model = st.text_input("Model", value="gemini 3.5-flash")
        base_url = ""
    else:
        base_url = st.text_input("Ollama URL", value="http://localhost:11434")
        model = st.text_input("Model", value="llama3.2")
        api_key = ""

    system_prompt = st.text_area("System prompt", value=DEFAULT_SYSTEM_PROMPT, height=100)
    temperature = st.slider("Temperature", 0.0, 1.5, 0.7, 0.1)
    history_limit = st.slider("Kitni purani baatein yaad rakhe", 2, 40, 12, 2)
    streaming = st.checkbox("Jawab stream ho (word-by-word)", value=True)

    st.divider()
    st.header("Documents (RAG)")
    use_docs = st.checkbox("Documents se jawab do", value=len(index) > 0,
                           help="Indexed documents me se relevant hisse dhoondh kar AI ko diye jayenge.")
    top_k = st.slider("Kitne hisse dhoondhe", 1, 8, 4)

    uploads = st.file_uploader("PDF / TXT / MD / CSV", accept_multiple_files=True,
                               type=["pdf", "txt", "md", "markdown", "csv"])
    if st.button("Documents index karo", use_container_width=True):
        if not uploads:
            st.warning("Pehle koi file chuno.")
        elif not api_key.strip():
            st.error("Indexing ke liye Gemini API key chahiye (embeddings ke liye).")
        else:
            bar = st.progress(0.0, text="Shuru...")
            added = 0
            for i, up in enumerate(uploads, 1):
                bar.progress((i - 1) / len(uploads), text=f"{up.name} padh raha hoon...")
                try:
                    text = rag_read_document(up.name, up.getvalue())
                    chunks = rag_chunk_text(text)
                    if not chunks:
                        raise rag_RagError("isme text nahi mila.")
                    vectors = rag_embed_texts(api_key.strip(), chunks)
                    index.remove_source(up.name)  # dobara upload par purana hatao
                    index.add(up.name, chunks, vectors)
                    added += len(chunks)
                except rag_RagError as e:
                    st.error(f"{up.name}: {e}")
            if added:
                index.save()
                st.success(f"{added} tukde index ho gaye. Ab sawaal poocho.")
            bar.progress(1.0, text="Ho gaya")

    if len(index):
        st.caption("Indexed: " + ", ".join(f"{f}" for f in index.files))
        if st.button("Index saaf karo", use_container_width=True):
            index.clear()
            index.save()
            st.rerun()

    st.divider()
    st.header("Awaaz (Sarvam)")
    sarvam_key = st.text_input("Sarvam API key", value=os.getenv("SARVAM_API_KEY", ""),
                               type="password", help="dashboard.sarvam.ai se key.")
    use_mic = st.checkbox("Mic se bolke sawaal", value=True)
    use_voice = st.checkbox("Jawab bolke sunao", value=True)
    stt_language = st.selectbox(
        "Mic ki bhasha", ["unknown"] + list(voice_TTS_LANGUAGES),
        format_func=lambda c: "Auto-detect" if c == "unknown" else f"{voice_TTS_LANGUAGES[c]} ({c})",
    )
    tts_language = st.selectbox(
        "Jawab kis bhasha me bole", ["auto"] + list(voice_TTS_LANGUAGES),
        format_func=lambda c: "Auto (mic jaisi bhasha)" if c == "auto" else f"{voice_TTS_LANGUAGES[c]} ({c})",
    )
    speaker = st.text_input("Awaaz (speaker)", value=voice_DEFAULT_SPEAKER)
    pace = st.slider("Bolne ki raftaar", 0.5, 2.0, 1.0, 0.05)

    st.divider()
    st.header("Chat history")
    if st.button("Naya chat", use_container_width=True):
        st.session_state.conv_id = store_new_conversation(con)
        st.session_state.messages = []
        st.rerun()

    conversations = store_list_conversations(con)
    if conversations:
        ids = [c["id"] for c in conversations]
        titles = {c["id"]: c["title"] or "Naya chat" for c in conversations}
        current = st.session_state.get("conv_id")
        pick = st.selectbox("Purane chat", ids,
                            index=ids.index(current) if current in ids else 0,
                            format_func=lambda i: titles[i][:40])
        if pick != current:
            st.session_state.conv_id = pick
            st.session_state.messages = store_messages(con, pick)
            st.rerun()
        if st.button("Yeh chat delete karo", use_container_width=True):
            store_delete_conversation(con, pick)
            st.session_state.conv_id = None
            st.session_state.messages = []
            st.rerun()

    st.divider()
    st.caption(f"Mera AI v{APP_VERSION} · {len(index)} tukde · {len(conversations)} chats")


# ---------------------------------------------------------------- state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "conv_id" not in st.session_state:
    st.session_state.conv_id = None
if "last_audio_hash" not in st.session_state:
    st.session_state.last_audio_hash = None
if "detected_lang" not in st.session_state:
    st.session_state.detected_lang = ""

# app khulte hi pichhla chat wapas kholo (history "yaaddasht" ka matlab yahi hai)
if st.session_state.conv_id is None:
    recent = store_list_conversations(con, limit=1)
    if recent:
        st.session_state.conv_id = recent[0]["id"]
        st.session_state.messages = store_messages(con, recent[0]["id"])


def ensure_conversation() -> str:
    if not st.session_state.conv_id:
        st.session_state.conv_id = store_new_conversation(con)
    return st.session_state.conv_id


def build_llm_messages(prompt: str, hits: list[dict]) -> list[dict]:
    """History + (agar RAG on hai) documents ka context joda hua sawaal."""
    history = [{"role": m["role"], "content": m["content"]}
               for m in st.session_state.messages[-history_limit:]]
    if not hits:
        return history

    context = rag_build_context(hits)
    augmented = (f"{DOCS_INSTRUCTION}\n\n=== DOCUMENTS ===\n{context}\n=== END ===\n\n"
                 f"Sawaal: {prompt}")
    return history[:-1] + [{"role": "user", "content": augmented}]


st.title("Mera AI")
st.caption("Documents me se jawab, awaaz me sawaal. Likho ya mic dabao.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Documents ke hisse"):
                for i, hit in enumerate(msg["sources"], 1):
                    st.markdown(f"**[{i}] {hit['source']}** · score {hit['score']:.2f}")
                    st.caption(hit["text"][:400] + ("..." if len(hit["text"]) > 400 else ""))
        if msg.get("audio"):
            st.audio(msg["audio"], format="audio/mp3")


def answer_prompt(prompt: str):
    conv_id = ensure_conversation()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    hits: list[dict] = []
    if use_docs and len(index):
        try:
            with st.spinner("Documents me dhoondh raha hoon..."):
                qvec = rag_embed_texts(api_key.strip(), [prompt], task_type="RETRIEVAL_QUERY")
                hits = index.search(qvec[0], k=top_k)
        except rag_RagError as e:
            st.warning(f"Documents search nahi hue, bina documents jawab de raha hoon: {e}")
            hits = []

    llm_messages = build_llm_messages(prompt, hits)

    with st.chat_message("assistant"):
        if provider.startswith("Gemini"):
            gen = gemini_stream(api_key.strip(), model.strip(), system_prompt,
                                llm_messages, temperature)
        else:
            gen = ollama_stream(base_url.strip(), model.strip(), system_prompt,
                                llm_messages, temperature)

        answer = ""
        try:
            if streaming:
                answer = st.write_stream(gen)
            else:
                with st.spinner("Soch raha hoon..."):
                    answer = "".join(gen)
                st.markdown(answer)
        except RuntimeError as e:
            st.error(str(e))
            st.session_state.messages.pop()  # adhoora turn na UI me, na DB me
            if not store_messages(con, conv_id):  # khaali chat pada na rahe
                store_delete_conversation(con, conv_id)
                st.session_state.conv_id = None
            st.stop()

        if hits:
            with st.expander("Documents ke hisse"):
                for i, hit in enumerate(hits, 1):
                    st.markdown(f"**[{i}] {hit['source']}** · score {hit['score']:.2f}")
                    st.caption(hit["text"][:400] + ("..." if len(hit["text"]) > 400 else ""))

        audio_bytes = None
        if use_voice and answer.strip():
            if not sarvam_key.strip():
                st.warning("Jawab bolne ke liye sidebar me Sarvam API key daalo.")
            else:
                lang = stt_language if tts_language == "auto" else tts_language
                if tts_language == "auto":
                    lang = st.session_state.detected_lang or "hi-IN"
                if lang not in voice_TTS_LANGUAGES:
                    lang = "hi-IN"
                with st.spinner("Awaaz bana raha hoon..."):
                    try:
                        audio_bytes = voice_speak(answer, sarvam_key.strip(), language_code=lang,
                                                  speaker=speaker.strip() or voice_DEFAULT_SPEAKER,
                                                  pace=pace)
                        st.audio(audio_bytes, format="audio/mp3", autoplay=True)
                    except voice_VoiceError as e:
                        st.warning(f"Awaaz nahi ban payi: {e}")

    message = {"role": "assistant", "content": answer}
    if hits:
        message["sources"] = hits
    if audio_bytes:
        message["audio"] = audio_bytes
    st.session_state.messages.append(message)
    # poora turn ek saath save — adhoora turn history me nahi jaata
    store_add_message(con, conv_id, "user", prompt)
    store_add_message(con, conv_id, "assistant", answer)


# ---------------------------------------------------------------- input
audio_value = st.audio_input("Ya bolo (mic) — record karke chhodo") if use_mic else None
prompt = st.chat_input("Apna sawaal likho...")

if prompt:
    if provider.startswith("Gemini") and not api_key.strip():
        st.error("Pehle sidebar me Gemini API key daalo (ya .env me GEMINI_API_KEY rakho).")
        st.stop()
    answer_prompt(prompt)

elif audio_value is not None:
    import hashlib

    audio_data = audio_value.getvalue()
    digest = hashlib.sha1(audio_data).hexdigest()
    if digest != st.session_state.last_audio_hash:
        st.session_state.last_audio_hash = digest
        if provider.startswith("Gemini") and not api_key.strip():
            st.error("Pehle sidebar me Gemini API key daalo.")
            st.stop()
        if not sarvam_key.strip():
            st.error("Mic ke liye sidebar me Sarvam API key daalo (dashboard.sarvam.ai).")
            st.stop()
        try:
            with st.spinner("Sun raha hoon..."):
                result = voice_transcribe(audio_data, sarvam_key.strip(), language_code=stt_language)
        except voice_VoiceError as e:
            st.error(str(e))
            st.stop()

        st.session_state.detected_lang = result["language_code"]
        st.info(f"Mic se suna: {result['transcript']}")
        answer_prompt(result["transcript"])
