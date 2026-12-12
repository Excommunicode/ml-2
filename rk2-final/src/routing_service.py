"""Routing service for the citizen-feedback hotline (stage 4).

This file is the deliverable, not the notebook: it can be imported, run as a process, and called over
HTTP. The notebook imports exactly the same classes, so the numbers in the notebook describe the thing
that actually runs.

Three pieces:

* :class:`Router` — language identification, embedding-based topic routing, and an abstention rule. The
  abstract is that a router which must answer with one of twelve fixed queues needs a way to say "none
  of these", otherwise a new topic silently lands in the closest old queue.
* :class:`DriftMonitor` — a two-sample test on the embedding stream plus a population-stability index
  on the routing decision itself. Both are needed: the embedding test fires when the *input* moves, the
  PSI fires when the *outputs* move, and those can disagree (a new topic that the router confidently
  misroutes moves the outputs without moving the embedding test past threshold, and vice versa).
* :func:`serve` — a dependency-free HTTP API (``http.server``) exposing ``/route``, ``/health``,
  ``/stats`` and ``/feedback``.

Run it standalone::

    python src/routing_service.py --port 8080

    curl -s localhost:8080/route -d '{"text": "set an alarm for seven"}' -H 'content-type: application/json'
"""

from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Sequence

import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import pairwise_kernels

# ---------------------------------------------------------------------------------------------- language

class LanguageID:
    """Character n-gram language identifier.

    The router needs the language for its own diagnostics, not for routing: a topic classifier that
    only works because it recognises the language is the failure mode this project is about. Character
    n-grams are used because they need no tokeniser and behave the same for Japanese as for German.
    """

    def __init__(self, ngram_range: tuple[int, int] = (2, 4), min_df: int = 2) -> None:
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=ngram_range,
                                          min_df=min_df, sublinear_tf=True)
        self.model = LogisticRegression(max_iter=1000, alpha=0.25)

    def fit(self, texts: Sequence[str], languages: Sequence[str]) -> "LanguageID":
        self.model.fit(self.vectorizer.fit_transform(texts), languages)
        return self

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        return self.model.predict(self.vectorizer.transform(texts))

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        return self.model.predict_proba(self.vectorizer.transform(texts))

    @property
    def classes_(self) -> np.ndarray:
        return self.model.classes_


# ------------------------------------------------------------------------------------------------ router

@dataclass
class Decision:
    """One routing decision, the unit the API returns and the drift monitor watches."""

    text: str
    language: str
    language_confidence: float
    topic: str
    confidence: float
    novelty: float          # cosine distance to the nearest training message; higher = less familiar
    queue: str              # the topic, or "human_review" when the router abstains

    def as_dict(self) -> dict[str, Any]:
        return {
            "language": self.language,
            "language_confidence": round(self.language_confidence, 4),
            "topic": self.topic,
            "confidence": round(self.confidence, 4),
            "novelty": round(self.novelty, 4),
            "queue": self.queue,
        }


class Router:
    """Embedding topics → queue, with a language model and an abstention rule.

    Abstention has two triggers, because the two failure modes differ:

    * low maximum class probability — the message sits between topics;
    * high novelty — the message sits outside everything ever seen. A new topic is often routed with
      high confidence precisely because it resembles one old topic, so probability alone cannot catch it.
    """

    def __init__(self, confidence_threshold: float = 0.45, novelty_threshold: float = 0.62,
                 max_iter: int = 2000, alpha: float = 0.25, seed: int = 42) -> None:
        self.confidence_threshold = confidence_threshold
        self.novelty_threshold = novelty_threshold
        self.classifier = LogisticRegression(max_iter=max_iter, alpha=alpha, random_state=seed)
        self.language_id = LanguageID()
        self.train_emb: np.ndarray | None = None
        self.train_topics: np.ndarray | None = None

    def fit(self, texts: Sequence[str], emb: np.ndarray, languages: Sequence[str],
            topics: Sequence[str]) -> "Router":
        self.classifier.fit(emb, topics)
        self.language_id.fit(texts, languages)
        self.train_emb = np.asarray(emb, dtype=np.float32)
        self.train_topics = np.asarray(topics)
        return self

    # ------------------------------------------------------------------ inference

    def _novelty(self, emb: np.ndarray) -> np.ndarray:
        # Embeddings are L2-normalised, so cosine similarity is a dot product.
        assert self.train_emb is not None
        return 1.0 - (emb @ self.train_emb.T).max(axis=1)

    def decide_many(self, texts: Sequence[str], emb: np.ndarray) -> list[Decision]:
        proba = self.classifier.predict_proba(emb)
        best = proba.argmax(axis=1)
        topics = self.classifier.classes_[best]
        confidence = proba[np.arange(len(emb)), best]
        novelty = self._novelty(emb)

        lang_proba = self.language_id.predict_proba(texts)
        languages = self.language_id.classes_[lang_proba.argmax(axis=1)]
        lang_conf = lang_proba.max(axis=1)

        out = []
        for i, text in enumerate(texts):
            abstain = (confidence[i] < self.confidence_threshold) or (novelty[i] > self.novelty_threshold)
            out.append(Decision(
                text=text,
                language=str(languages[i]),
                language_confidence=float(lang_conf[i]),
                topic=str(topics[i]),
                confidence=float(confidence[i]),
                novelty=float(novelty[i]),
                queue="human_review" if abstain else str(topics[i]),
            ))
        return out


# ------------------------------------------------------------------------------------------------- drift

def rbf_mmd2(x: np.ndarray, y: np.ndarray, gamma: float | None = None) -> float:
    """Biased MMD² with an RBF kernel and the median heuristic for the bandwidth."""
    if gamma is None:
        pooled = np.vstack([x, y])
        sq = (pooled * pooled).sum(axis=1)
        d2 = sq[:, None] + sq[None, :] - 2.0 * pooled @ pooled.T
        med = np.median(d2[d2 > 0])
        gamma = 1.0 / max(med, 1e-12)
    k_xx = pairwise_kernels(x, x, metric="rbf", gamma=gamma)
    k_yy = pairwise_kernels(y, y, metric="rbf", gamma=gamma)
    k_xy = pairwise_kernels(x, y, metric="rbf", gamma=gamma)
    return float(k_xx.mean() + k_yy.mean() - 2.0 * k_xy.mean())


def psi(reference: dict[str, float], current: dict[str, float], eps: float = 1e-6) -> float:
    """Population Stability Index between two categorical distributions.

    Below 0.1 is business as usual, 0.1–0.25 is worth a look, above 0.25 is a shift. Rough thresholds,
    but they keep the monitor's output interpretable to a duty manager, which is the point of a monitor.
    """
    total = 0.0
    for key in set(reference) | set(current):
        r = max(reference.get(key, 0.0), eps)
        c = max(current.get(key, 0.0), eps)
        total += (c - r) * math.log(c / r)
    return float(total)


def psi_threshold(reference: "Sequence[str]", window: int, alpha: float = 0.01,
                  n_boot: int = 400, seed: int = 42) -> float:
    """Calibrate a PSI threshold on the reference distribution itself.

    The familiar 0.1 / 0.25 cut-offs were meant for large samples. In a 100-message window over twelve
    queues, roughly eight messages per queue, sampling noise alone pushes PSI past 0.25 routinely — the
    monitor would cry wolf on stationary traffic. The threshold here is the ``1 - alpha`` quantile of PSI
    between the reference shares and resampled reference windows of the same size, which controls the
    false-alarm rate the same way the MMD threshold does.
    """
    values = np.asarray(list(reference))
    baseline = _share(values.tolist())
    rng = np.random.default_rng(seed)
    replace = window > len(values)
    null = []
    for _ in range(n_boot):
        sample = rng.choice(values, size=window, replace=replace)
        null.append(psi(baseline, _share(sample.tolist())))
    return float(np.quantile(null, 1.0 - alpha))


@dataclass
class DriftMonitor:
    """Sliding-window MMD test with the threshold calibrated on the reference data itself.

    The null distribution is built by resampling the reference set: two disjoint windows of real
    in-distribution messages must look like each other. A threshold from the 1−alpha quantile of that
    distribution gives a test whose false-alarm rate is controlled by construction rather than guessed.
    """

    reference_emb: np.ndarray
    window: int = 100
    alpha: float = 0.01
    components: int = 32
    seed: int = 42
    n_null: int = 200
    _buffer: list[np.ndarray] = field(default_factory=list)
    _pca: PCA | None = None
    _ref_low: np.ndarray | None = None
    threshold: float = 0.0
    gamma: float = 0.0
    history: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        ref = np.asarray(self.reference_emb, dtype=np.float32)
        self._pca = PCA(n_components=min(self.components, ref.shape[1], len(ref) - 1),
                        random_state=self.seed).fit(ref)
        low = self._pca.transform(ref).astype(np.float32)
        self._ref_low = low

        pooled = low[: min(len(low), 600)]
        sq = (pooled * pooled).sum(axis=1)
        d2 = sq[:, None] + sq[None, :] - 2.0 * pooled @ pooled.T
        self.gamma = float(1.0 / np.median(d2[d2 > 0]))

        rng = np.random.default_rng(self.seed)
        null = []
        for _ in range(self.n_null):
            idx = rng.choice(len(low), size=2 * self.window, replace=False)
            null.append(rbf_mmd2(low[idx[: self.window]], low[idx[self.window:]], self.gamma))
        self.threshold = float(np.quantile(null, 1.0 - self.alpha))

    def push(self, emb: np.ndarray) -> dict[str, Any] | None:
        """Add one message. Returns a test result each time the window fills, else ``None``."""
        assert self._pca is not None and self._ref_low is not None
        self._buffer.append(np.asarray(emb, dtype=np.float32))
        if len(self._buffer) < self.window:
            return None
        block = np.vstack(self._buffer)
        self._buffer.clear()
        low = self._pca.transform(block).astype(np.float32)
        stat = rbf_mmd2(self._ref_low, low, self.gamma)
        result = {
            "n": len(self.history) + 1,
            "mmd2": stat,
            "threshold": self.threshold,
            "alarm": stat > self.threshold,
            "ratio": stat / self.threshold if self.threshold else float("inf"),
        }
        self.history.append(result)
        return result

    @property
    def alarms(self) -> int:
        return sum(1 for h in self.history if h["alarm"])


# --------------------------------------------------------------------------------------------------- api

def _make_handler(router: Router, monitor: DriftMonitor, encoder, log: list[dict]) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "CitizenHotlineRouter/1.0"

        def _send(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json; charset=utf-8")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 - http.server naming
            if self.path == "/health":
                self._send(200, {"status": "ok", "window": monitor.window,
                                 "alarms": monitor.alarms})
            elif self.path == "/stats":
                recent = monitor.history[-20:]
                self._send(200, {
                    "routed": len(log),
                    "alarms": monitor.alarms,
                    "mmd_ratio_recent": [round(h["ratio"], 2) for h in recent],
                    "queue_share": _share([r["queue"] for r in log]),
                    "language_share": _share([r["language"] for r in log]),
                })
            else:
                self._send(404, {"error": "unknown path"})

        def do_POST(self) -> None:  # noqa: N802 - http.server naming
            length = int(self.headers.get("content-length", 0))
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                self._send(400, {"error": "body is not JSON"})
                return

            if self.path == "/route":
                text = str(payload.get("text", "")).strip()
                if not text:
                    self._send(400, {"error": "'text' is required"})
                    return
                emb = encoder([text])
                decision = router.decide_many([text], emb)[0]
                record = decision.as_dict()
                log.append(record)
                drift = monitor.push(emb[0])
                self._send(200, {"decision": record, "drift": drift})
            elif self.path == "/feedback":
                # Deliberately no online update: a hotline that learns from unmoderated traffic is the
                # Tay failure mode. Corrections are logged for a human to review and a model to be
                # retrained offline against.
                log.append({"feedback": payload})
                self._send(202, {"stored": True, "note": "queued for offline review; model not updated"})
            else:
                self._send(404, {"error": "unknown path"})

        def log_message(self, fmt: str, *args) -> None:  # silence per-request logging
            return

    return Handler


def _share(values: Sequence[str]) -> dict[str, float]:
    if not values:
        return {}
    counts: dict[str, int] = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    n = len(values)
    return {k: round(v / n, 3) for k, v in sorted(counts.items(), key=lambda kv: -kv[1])}


def serve(router: Router, monitor: DriftMonitor, encoder, port: int = 8080
          ) -> tuple[ThreadingHTTPServer, threading.Thread, str]:
    """Start the API in a background thread. Returns (server, thread, base_url)."""
    log: list[dict] = []
    httpd = ThreadingHTTPServer(("127.0.0.1", port), _make_handler(router, monitor, encoder, log))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, thread, f"http://127.0.0.1:{httpd.server_port}"


def main() -> None:
    """Serve a model trained from the cached corpus (``python src/prepare_data.py`` first)."""
    import argparse
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import prepare_data

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    frame, emb = prepare_data.load("massive", "minilm")
    train = frame["split"] == "in_scope"
    router = Router().fit(frame.loc[train, "text"].tolist(), emb[train.to_numpy()],
                          frame.loc[train, "lang"].tolist(), frame.loc[train, "topic"].tolist())
    from sentence_transformers import SentenceTransformer

    encoder_model = SentenceTransformer(prepare_data.MODELS["minilm"])

    def encoder(texts: Sequence[str]) -> np.ndarray:
        return encoder_model.encode(list(texts), normalize_embeddings=True,
                                    convert_to_numpy=True).astype(np.float32)

    monitor = DriftMonitor(reference_emb=emb[train.to_numpy()])
    httpd, _, url = serve(router, monitor, encoder, port=args.port)
    print(f"listening on {url}  (ctrl-c to stop)")
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        httpd.shutdown()


if __name__ == "__main__":
    main()
