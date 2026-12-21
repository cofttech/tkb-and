"""Title and venue vectors (OpenAI text-embedding-3-small, 1536 dimensions), cached by SHA-1 of the cleaned text.

The vectors are computed once per distinct title or venue. A missing title gets a zero vector (no title evidence).
"""
import hashlib
import os
import time
from pathlib import Path

import numpy as np

from .text import clean_optional_text, venue_text

DIM = 1536
MODEL = "text-embedding-3-small"
ZERO = np.zeros(DIM, dtype=np.float32)


def sha1(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


class EmbeddingStore:
    def __init__(self):
        self.title, self.venue = {}, {}

    # ---------- cache files ----------
    def load_npz(self, path, kind):
        """Load an .npz file with arrays 'hashes' and 'emb' (or 'embeddings') into the title or venue store."""
        z = np.load(path)
        emb = z["emb"] if "emb" in z.files else z["embeddings"]
        (self.title if kind == "title" else self.venue).update(
            zip(z["hashes"].astype(str).tolist(), emb.astype(np.float32)))

    def load_dir(self, folder):
        """Load every title_*.npz and venue_*.npz file of a folder."""
        for p in sorted(Path(folder).glob("*.npz")):
            self.load_npz(p, "venue" if p.name.startswith("venue") else "title")

    def save_npz(self, path, kind):
        d = self.title if kind == "title" else self.venue
        np.savez(path, hashes=np.array(list(d)), emb=np.vstack(list(d.values())).astype(np.float16))

    # ---------- missing texts ----------
    def missing(self, df):
        t = sorted({clean_optional_text(x) for x in df.title} - {""})
        t = [(sha1(s), s) for s in t if sha1(s) not in self.title]
        v = sorted({venue_text(x) for x in df.venue} - {""})
        v = [(sha1(s), s) for s in v if sha1(s) not in self.venue]
        return t, v

    def embed_missing(self, df, budget_usd=1.0, api_key=None):
        """Embed titles and venues that are not cached (requires the openai package and an API key)."""
        t, v = self.missing(df)
        cost = (sum(len(s) for _, s in t) + sum(len(s) for _, s in v)) / 4 / 1e6 * 0.02
        print(f"to embed: {len(t)} titles, {len(v)} venues (about USD {cost:.4f})")
        if not (t or v):
            return
        if cost > budget_usd:
            raise RuntimeError("Embedding cost above the budget; raise budget_usd to continue.")
        import openai
        client = openai.OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))

        def batch(items):
            for attempt in range(8):
                try:
                    r = client.embeddings.create(model=MODEL, input=[x for _, x in items])
                    return [(k, np.array(d.embedding, dtype=np.float32)) for (k, _), d in zip(items, r.data)]
                except (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError, openai.InternalServerError):
                    time.sleep(min(90, 2 ** attempt * 3))
            raise RuntimeError("OpenAI embedding failed repeatedly.")
        for todo, store in [(t, self.title), (v, self.venue)]:
            for i in range(0, len(todo), 200):
                store.update(batch(todo[i:i + 200]))

    # ---------- vectors ----------
    def title_vecs(self, titles):
        out = []
        for t in titles:
            s = clean_optional_text(t)
            out.append(self.title.get(sha1(s), ZERO) if s else ZERO)
        return np.vstack(out) if out else np.zeros((0, DIM), np.float32)

    def venue_vecs(self, venues):
        out = []
        for v in venues:
            s = venue_text(v)
            out.append(self.venue[sha1(s)].astype(np.float32) if s else ZERO)
        return np.vstack(out) if out else np.zeros((0, DIM), np.float32)
