"""Build the cached corpora and sentence embeddings for the rk2-final project.

Two public corpora are used, for two different jobs:

* **MASSIVE** (AmazonScience/massive, v1.1, 51 locales) — parallel utterances with an *intent* and a
  *scenario* label. Parallel means the same sentence exists in every language, which is the only way to
  ask "do clusters follow language or meaning?" without confounding the two.
* **MLSUM** (reciTAL/mlsum, de/es/fr/ru) — real news articles with a topic label. Not parallel, so it
  cannot separate language from meaning by construction; it is the external check that the effect is
  not an artefact of one synthetic-ish corpus.

Both are downloaded as parquet from the Hugging Face auto-converted branch, because `datasets` 5.x no
longer executes dataset scripts. Everything is cached under ``data/``; after the first run the
notebooks never touch the network.

Usage::

    python src/prepare_data.py            # build whatever is missing
    python src/prepare_data.py --force    # rebuild everything
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SEED = 42

# ----------------------------------------------------------------------------------------------- corpora

# Six languages with a wide typological spread. Japanese is agglutinating and written without spaces,
# Russian is fusional with a Cyrillic script: if a language effect exists, these two should show it.
LANGS = {
    "en-US": "English",
    "de-DE": "German",
    "es-ES": "Spanish",
    "fr-FR": "French",
    "ru-RU": "Russian",
    "ja-JP": "Japanese",
}

_SCENARIOS = [
    "social", "transport", "calendar", "play", "news", "datetime", "recommendation", "email",
    "iot", "general", "audio", "lists", "qa", "cooking", "takeaway", "music", "alarm", "weather",
]

# Twelve scenarios are "in scope" for the hotline; six are held out and only ever appear in the drift
# stream of stage 4, where they are a genuinely new topic rather than a relabelled old one.
IN_SCOPE = ["calendar", "datetime", "email", "lists", "music", "qa", "recommendation", "social",
            "transport", "weather", "alarm", "audio"]
HELD_OUT = ["cooking", "general", "iot", "news", "play", "takeaway"]

MASSIVE_PARQUET = "refs/convert/parquet"
MASSIVE_REPO = "AmazonScience/massive"


def _intent_names() -> list[str]:
    """Intent names in label-id order, from the dataset card's builder script."""
    from huggingface_hub import hf_hub_download

    script = Path(hf_hub_download(MASSIVE_REPO, "massive.py", repo_type="dataset"))
    text = script.read_text()
    block = text[text.index("_INTENTS = ["):]
    block = block[: block.index("]")]
    return [w.strip(" '\n") for w in block.split("[", 1)[1].split(",")]


def _massive_locale(locale: str, cache_dir: str | None) -> pd.DataFrame:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        MASSIVE_REPO, f"{locale}/train/0000.parquet", repo_type="dataset",
        revision=MASSIVE_PARQUET, cache_dir=cache_dir,
    )
    return pd.read_parquet(path)


def build_massive(per_class: int = 60, heldout_per_class: int = 30, seed: int = SEED) -> pd.DataFrame:
    """Balanced sample: ``per_class`` utterances per (scenario, language) for the in-scope scenarios."""
    intents = _intent_names()
    cache_dir = os.environ.get("HF_CACHE_DIR")
    rng = np.random.default_rng(seed)
    frames = []

    for locale, language in LANGS.items():
        df = _massive_locale(locale, cache_dir)
        df = df.assign(
            lang=locale,
            language=language,
            scenario_name=df["scenario"].map(dict(enumerate(_SCENARIOS))),
            intent_name=df["intent"].map(dict(enumerate(intents))),
            text=df["utt"].astype(str),
        )[["lang", "language", "scenario_name", "intent_name", "text"]]

        for name, keep, split in ((IN_SCOPE, per_class, "in_scope"), (HELD_OUT, heldout_per_class, "held_out")):
            for scenario in name:
                block = df[df["scenario_name"] == scenario]
                take = min(keep, len(block))
                idx = rng.choice(len(block), size=take, replace=False)
                chosen = block.iloc[np.sort(idx)].assign(split=split)
                frames.append(chosen)

    out = pd.concat(frames, ignore_index=True)
    out = out.rename(columns={"scenario_name": "topic", "intent_name": "intent"})
    out["row_id"] = np.arange(len(out))
    return out[["row_id", "split", "lang", "language", "topic", "intent", "text"]]


# MLSUM keeps each outlet's own category names, so the four categories that exist in all four
# languages have to be mapped by hand. The mapping is coarse and the categories are not guaranteed to
# mean the same thing in Munich and Moscow — that is stated in the notebook rather than hidden.
MLSUM_LANGS = {"de": "German", "es": "Spanish", "fr": "French", "ru": "Russian"}
MLSUM_TOPICS = ["politics", "economy", "sport", "society"]

# Each outlet names its sections in its own language and its own way ("politica actualidad" in El
# País, "politique" in Le Monde). Matching on a stem is the only sane way to get four comparable
# categories; the equivalence is coarse and that is stated in the notebook rather than hidden.
MLSUM_MAP: dict[str, list[tuple[str, str]]] = {
    "de": [("politik", "politics"), ("wirtschaft", "economy"), ("sport", "sport"), ("panorama", "society")],
    "es": [("politica", "politics"), ("economia", "economy"), ("deportes", "sport"), ("sociedad", "society")],
    "fr": [("politique", "politics"), ("economie", "economy"), ("sport", "sport"), ("societe", "society")],
    "ru": [("politics", "politics"), ("economics", "economy"), ("sport", "sport"), ("social", "society")],
}


def _map_topic(locale: str, raw: str) -> str | None:
    low = raw.lower()
    for needle, topic in MLSUM_MAP[locale]:
        if needle in low:
            return topic
    return None



def build_mlsum(per_class: int = 250, seed: int = SEED) -> pd.DataFrame:
    """Balanced news sample: ``per_class`` articles per (topic, language).

    The text is the headline plus the MLSUM summary, not a truncated body: a summary is a complete
    sentence or two, which is the closest thing a news corpus has to a hotline message, and cutting an
    article at 400 characters mid-word would leave a vector dominated by an arbitrary fragment.
    """
    from huggingface_hub import hf_hub_download

    rng = np.random.default_rng(seed + 1)
    frames = []

    for locale, language in MLSUM_LANGS.items():
        # The Russian test split holds only 757 articles, too few for a 4x250 balanced sample; the split
        # does not matter here because MLSUM is only clustered and scored, never used to train a model.
        split = "train" if locale == "ru" else "test"
        path = hf_hub_download("mteb/mlsum", f"{locale}/{split}-00000-of-00001.parquet",
                               repo_type="dataset")
        df = pd.read_parquet(path)
        df = df.assign(mapped_topic=[_map_topic(locale, t) for t in df["topic"].astype(str)])
        df = df.dropna(subset=["mapped_topic"])
        for topic in MLSUM_TOPICS:
            block = df[df["mapped_topic"] == topic]
            take = min(per_class, len(block))
            idx = rng.choice(len(block), size=take, replace=False)
            chosen = block.iloc[np.sort(idx)]
            text = (chosen["title"].astype(str).str.strip() + ". "
                    + chosen["summary"].astype(str).str.strip()).str[:400]
            frames.append(pd.DataFrame({
                "lang": locale, "language": language, "topic": topic, "text": text,
            }))

    out = pd.concat(frames, ignore_index=True)
    out["row_id"] = np.arange(len(out))
    return out[["row_id", "lang", "language", "topic", "text"]]


# ---------------------------------------------------------------------------------------------- models

MODELS = {
    # Vanilla multilingual masked language model. No sentence-level alignment objective was ever
    # applied to it, which is the point: this is the encoder you get by reaching for "a multilingual
    # BERT", and it is the regime the project's thesis is about.
    "mbert": "bert-base-multilingual-cased",
    # A small, fast, widely used *sentence-tuned* encoder: 384 dimensions, 128-token window,
    # contrastively trained on parallel sentences.
    "minilm": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    # The strong-alignment model: 768 dimensions, trained on 6B translation pairs.
    "labse": "sentence-transformers/LaBSE",
}

# Models that are not sentence-transformers checkpoints are mean-pooled from their last hidden state.
MEANPOOLED = {"mbert"}
MAX_TOKENS = 128  # the MiniLM window; truncating every model here keeps the comparison like-for-like


def _meanpool_embed(texts: list[str], model_name: str, batch_size: int = 64) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                              max_length=MAX_TOKENS, return_tensors="pt")
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            chunks.append(((hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-6)).numpy())
    emb = np.vstack(chunks)
    return (emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)).astype(np.float32)


def embed(texts: list[str], model_key: str = "minilm", batch_size: int = 128) -> np.ndarray:
    if model_key in MEANPOOLED:
        return _meanpool_embed(texts, MODELS[model_key], batch_size=min(batch_size, 64))

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODELS[model_key])
    emb = model.encode(
        texts, batch_size=batch_size, convert_to_numpy=True, normalize_embeddings=True,
        show_progress_bar=len(texts) > 1000,
    )
    return emb.astype(np.float32)


def _embedding_path(corpus: str, model_key: str) -> Path:
    return DATA / f"emb_{corpus}_{model_key}.npz"


def ensure_embeddings(corpus: str, frame: pd.DataFrame, model_key: str) -> np.ndarray:
    path = _embedding_path(corpus, model_key)
    if path.exists():
        return np.load(path)["emb"]
    print(f"embedding {corpus} with {model_key} ({len(frame)} texts) ...")
    emb = embed(frame["text"].tolist(), model_key)
    np.savez_compressed(path, emb=emb)
    return emb


# ------------------------------------------------------------------------------------------------- api


def build(force: bool = False, models: tuple[str, ...] = ("minilm", "mbert", "labse")) -> None:
    DATA.mkdir(exist_ok=True)

    massive_path = DATA / "massive.parquet"
    if force or not massive_path.exists():
        print("sampling MASSIVE ...")
        build_massive().to_parquet(massive_path, index=False)
    massive = pd.read_parquet(massive_path)
    print(f"massive: {len(massive)} rows | {massive['lang'].nunique()} languages | "
          f"{massive['topic'].nunique()} topics | {massive['split'].value_counts().to_dict()}")

    mlsum_path = DATA / "mlsum.parquet"
    if force or not mlsum_path.exists():
        print("sampling MLSUM ...")
        build_mlsum().to_parquet(mlsum_path, index=False)
    mlsum = pd.read_parquet(mlsum_path)
    print(f"mlsum:   {len(mlsum)} rows | {mlsum['lang'].nunique()} languages | "
          f"{mlsum['topic'].nunique()} topics")

    for model_key in models:
        ensure_embeddings("massive", massive, model_key)
        ensure_embeddings("mlsum", mlsum, model_key)
        print(f"embeddings ready for {model_key}")


def load(corpus: str, model_key: str = "minilm") -> tuple[pd.DataFrame, np.ndarray]:
    """Return (metadata frame, L2-normalised embeddings) for a corpus."""
    frame = pd.read_parquet(DATA / f"{corpus}.parquet")
    emb = np.load(_embedding_path(corpus, model_key))["emb"]
    if len(frame) != len(emb):
        raise RuntimeError(f"{corpus}/{model_key}: {len(frame)} rows but {len(emb)} vectors")
    return frame, emb


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="rebuild every cache file")
    parser.add_argument("--models", default="minilm,mbert,labse",
                        help="comma separated: minilm,mbert,labse")
    args = parser.parse_args()
    build(force=args.force, models=tuple(m.strip() for m in args.models.split(",") if m.strip()))
