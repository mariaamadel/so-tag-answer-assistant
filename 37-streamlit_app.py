"""Stack Overflow Tag & Answer Assistant - Streamlit front end.

Same system as notebooks/05_demo.ipynb: on a question typed by hand it returns

1. the top five tags with their scores, from the best tag classifier of 03,
2. the three most similar existing questions, from the inverted-index retriever,
3. the best-scored answer of the closest question, which is the QA half.

Nothing is trained here. Every artifact in artifacts/ is the saved output of
notebooks 02 and 03; the cleaning and retrieval code below is the same code as
the notebook, kept identical so the numbers match.
"""
import html
import io
import json
import os
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from scipy import sparse

ROOT = Path(os.environ.get("NLP_PROJECT_DIR", Path(__file__).resolve().parent))


def _folder(name):
    """Files sit in artifacts/ and data_processed/ in the full package, and flat
    at the repository root when uploaded through GitHub's web uploader."""
    preferred = ROOT / name
    return preferred if preferred.is_dir() else ROOT


DATA_PROC = _folder("data_processed")
ARTIFACTS = _folder("artifacts")

MAX_BODY_CHARS = 1500
MAX_CODE_CHARS = 600

# ---------------------------------------------------------------- cleaning
# Identical to notebook 01 / notebook 05.
CODE_BLOCK_RE = re.compile(r"<(pre|code)\b[^>]*>(.*?)</\1>", re.S | re.I)
ANY_TAG_RE = re.compile(r"<[^>]{1,300}>")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
WS_RE = re.compile(r"\s+")
TOKEN_RE = re.compile(r"[A-Za-z.][A-Za-z0-9_#+.]*")


def split_code(raw):
    raw = "" if not isinstance(raw, str) else raw
    blocks = [m.group(2) for m in CODE_BLOCK_RE.finditer(raw)]
    return CODE_BLOCK_RE.sub(" ", raw), " ".join(blocks)


def strip_markup(s):
    s = html.unescape(s or "")
    s = ANY_TAG_RE.sub(" ", s)
    s = URL_RE.sub(" URL ", s)
    return WS_RE.sub(" ", s).strip()


def tokenize(s):
    s = (s or "").replace(".net", " dotnet ")
    toks = [t.strip(".").lower() for t in TOKEN_RE.findall(s)]
    return [t for t in toks if t and (len(t) > 1 or t in {"c", "r", "go"})]


def clean_question(title, body):
    text, code = split_code(body)
    text_all = " ".join([strip_markup(title), strip_markup(text), strip_markup(code)]).strip()
    return text_all[:MAX_BODY_CHARS]


# ---------------------------------------------------------------- retriever
class InvertedIndexCosine:
    """Sparse cosine top-k search over a CSR matrix, written from scratch."""

    def __init__(self, Xcsr):
        Xc = Xcsr.tocsc()
        self.n_docs, self.n_feat = Xc.shape
        self.indptr = Xc.indptr.astype(np.int64)
        self.indices = Xc.indices.astype(np.int32)
        self.data = Xc.data.astype(np.float32)
        norms = np.sqrt(np.asarray(Xcsr.multiply(Xcsr).sum(axis=1)).ravel()).astype(np.float32)
        self.norms = np.where(norms == 0, 1.0, norms)

    def search(self, Qcsr, k=10):
        n_q = Qcsr.shape[0]
        out_idx = np.zeros((n_q, k), dtype=np.int32)
        out_score = np.zeros((n_q, k), dtype=np.float32)
        for r in range(n_q):
            lo, hi = Qcsr.indptr[r], Qcsr.indptr[r + 1]
            feats, wq = Qcsr.indices[lo:hi], Qcsr.data[lo:hi]
            if len(feats) == 0:
                out_idx[r] = -1
                continue
            starts = self.indptr[feats]
            ends = self.indptr[feats + 1]
            lens = ends - starts
            docs = np.concatenate([self.indices[s:e] for s, e in zip(starts, ends)])
            vals = np.concatenate([self.data[s:e] for s, e in zip(starts, ends)])
            score = np.zeros(self.n_docs, dtype=np.float32)
            np.add.at(score, docs, vals * np.repeat(wq, lens))
            score /= self.norms
            top = np.argpartition(-score, min(k, self.n_docs - 1))[:k]
            order = top[np.argsort(-score[top])]
            out_idx[r, :len(order)] = order
            out_score[r, :len(order)] = score[order]
        return out_idx, out_score


def l2norm_rows(M):
    M = M.tocsr(copy=True)
    n = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel())
    n[n == 0] = 1.0
    return sparse.diags(1.0 / n) @ M


# ---------------------------------------------------------------- artifacts
def read_bytes(name):
    """Read an artifact, joining .part chunks in memory when the repository holds it
    split. GitHub's web uploader refuses the larger files, so the matrix, the tagger
    and the answers are committed as chunks and rejoined here at startup."""
    single = ARTIFACTS / name
    if single.exists():
        return single.read_bytes()
    parts = sorted(ARTIFACTS.glob(name + ".part*"))
    if not parts:
        raise FileNotFoundError(f"neither {name} nor its .part chunks are in {ARTIFACTS}")
    return b"".join(p.read_bytes() for p in parts)


@st.cache_resource(show_spinner="Loading the saved artifacts...")
def load_resources():
    meta = json.loads(read_bytes("tag_vocab.json"))
    top_tags = meta["top_tags"]
    best = json.loads(read_bytes("best_model.json"))
    tagger = joblib.load(io.BytesIO(read_bytes("best_tagger.joblib")))
    tfidf = joblib.load(io.BytesIO(read_bytes("tfidf_vectorizer.joblib")))
    x_train = sparse.load_npz(io.BytesIO(read_bytes("tfidf_train.npz")))

    questions = pd.read_parquet(io.BytesIO(read_bytes("questions.parquet")))
    train_q = questions[questions["split"] == "train"].reset_index(drop=True)
    best_answers = pd.read_parquet(io.BytesIO(read_bytes("best_answer.parquet")))
    answer_of = dict(zip(best_answers["ParentId"].astype(int), best_answers["body_text"].astype(str)))

    index = InvertedIndexCosine(l2norm_rows(x_train))
    examples = json.loads(read_bytes("examples.json"))
    return dict(top_tags=top_tags, best=best, tagger=tagger, tfidf=tfidf, x_train=x_train,
                questions=questions, train_q=train_q, answer_of=answer_of,
                index=index, examples=examples)


# ---------------------------------------------------------------- the three answers
def tag_scores(tfidf, tagger, text_all):
    xq = tfidf.transform([text_all])
    cols = []
    for m in tagger["models"]:
        if m is None:
            cols.append(np.array([-1e3], dtype=np.float32))
        elif hasattr(m, "predict_proba"):
            cols.append(m.predict_proba(xq)[:, 1])
        else:
            cols.append(m.decision_function(xq))
    return np.column_stack(cols)[0]


def predict(res, title, body, k_tags=5, k_similar=3):
    if not (title or "").strip() and not (body or "").strip():
        return "Type a question first.", pd.DataFrame(), ""

    top_tags, tagger = res["top_tags"], res["tagger"]
    text_all = clean_question(title, body)
    S = tag_scores(res["tfidf"], tagger, text_all)
    order = np.argsort(-S)[:k_tags]
    tags_md = "\n".join(
        f"- **{top_tags[j]}** \u00b7 score {S[j]:.3f}" +
        (" \u00b7 above its tuned threshold" if tagger["thresholds"] is not None and S[j] >= tagger["thresholds"][j] else "")
        for j in order)

    xq = l2norm_rows(res["tfidf"].transform([text_all]))
    idx, score = res["index"].search(xq, k=k_similar)
    rows = []
    for rank, (d, s) in enumerate(zip(idx[0], score[0]), 1):
        if d < 0:
            continue
        r = res["train_q"].iloc[int(d)]
        rows.append({"rank": rank, "similarity": round(float(s), 3), "question": int(r["Id"]),
                     "title": r["title_text"][:90], "tags": r["tags_top20"]})
    similar = pd.DataFrame(rows)

    if len(similar):
        top_id = int(similar.iloc[0]["question"])
        ans = res["answer_of"].get(top_id, "")
        answer_md = (f"### Best answer for question {top_id}\n\n{ans[:1200]}" if ans
                     else f"Question {top_id} has no answer in the corpus.")
    else:
        answer_md = "No similar question found."

    return tags_md, similar, answer_md


# ---------------------------------------------------------------- interface
def main():
    st.set_page_config(page_title="Stack Overflow Tag & Answer Assistant",
                       page_icon="\U0001F4AC", layout="centered")
    res = load_resources()
    best = res["best"]

    st.markdown("# Stack Overflow Tag & Answer Assistant")
    st.markdown("Paste a question. The system predicts its tags, finds the most similar question "
                "already in the corpus, and shows that question's best-scored answer.")
    st.markdown(f"*Best model: {best['best_representation']} + {best['best_classifier']}, "
                f"test micro-F1@5 {best['best_micro_f1_at_5']:.3f} on {len(res['questions']):,} threads.*")

    st.session_state.setdefault("title_in", "")
    st.session_state.setdefault("body_in", "")

    def _load_example(i):
        st.session_state["title_in"] = res["examples"][i]["title"]
        st.session_state["body_in"] = res["examples"][i]["body"]
        st.session_state.pop("result", None)

    st.text_area("Question title", key="title_in", height=80,
                 placeholder="How do I merge two dictionaries in a single expression?")
    st.text_area("Question body", key="body_in", height=180,
                 placeholder="I have two dicts and want to combine them without a loop...")

    run = st.button("Predict tags and find similar questions", type="primary")

    st.markdown("**Examples**")
    cols = st.columns(len(res["examples"]))
    for i, col in enumerate(cols):
        with col:
            st.button(res["examples"][i]["title"][:42], key=f"ex{i}",
                      on_click=_load_example, args=(i,), width='stretch')

    if run:
        st.session_state["result"] = predict(res, st.session_state["title_in"],
                                             st.session_state["body_in"])

    if "result" in st.session_state:
        tags_md, similar, answer_md = st.session_state["result"]
        st.markdown("**Predicted tags**")
        st.markdown(tags_md)
        st.markdown("**Most similar existing questions**")
        st.dataframe(similar, hide_index=True, width='stretch')
        st.markdown("**Best answer of the closest question**")
        st.markdown(answer_md)


if __name__ == "__main__":
    main()
