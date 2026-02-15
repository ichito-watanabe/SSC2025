# export_top20_candidates_mix_only_fixed.py
# -*- coding: utf-8 -*-

import os
import re
import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


# =========================================================
# Windows / 権限対策: HuggingFaceキャッシュを自分で書ける場所へ
#   - ここがないと C:\Users\<user>\.cache で WinError 5 が出ることがある
# =========================================================
HF_CACHE_DIR = Path("hf_cache").resolve()
HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("HF_HUB_CACHE", str(HF_CACHE_DIR / "hub"))
os.environ.setdefault("TRANSFORMERS_CACHE", str(HF_CACHE_DIR / "transformers"))


# =========================
# 入力 / 出力
# =========================
BASE_TSV  = r"input/base_stories.tsv"
QUERY_TSV = r"input/fiction_stories_test.tsv"

OUT_DIR = Path("out")
OUT_DIR.mkdir(exist_ok=True)

OUT_CSV = OUT_DIR / "cand/test_top25_candidates.csv"

TOP_K = 25


# =========================
# 固定パラメータ
# =========================
FIX_TOP    = 0
MMR_LAMBDA = 0.6

W_CHAR = 0.55
W_BM25 = 1.0 - W_CHAR

TOP2_W1 = 0.7
TOP2_W2 = 1.0 - TOP2_W1

POOL_MIX = 250

W_LEX = 0.4
W_EMB = 0.6


# =========================
# embedding models
# =========================
EMB_MODEL = "cl-nagoya/ruri-v3-310m"  
SIM_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # MMR多様性用

EMB_BATCH_SIZE = 64
EMB_NORMALIZE = True

QUERY_PREFIX = "検索クエリ: "
DOC_PREFIX   = "検索文書: "


# =========================
# tokenization / utils
# =========================
_ws_re = re.compile(r"\s+")
WORD_RE = re.compile(r"[A-Za-z0-9]+|[\u3040-\u309F]+|[\u30A0-\u30FF]+|[\u4E00-\u9FFF]+")

def norm_story(s: str) -> str:
    return _ws_re.sub(" ", str(s).strip())

def simple_tokenize(text: str):
    return WORD_RE.findall(text or "")

def row_minmax(M: np.ndarray) -> np.ndarray:
    mn = M.min(axis=1, keepdims=True)
    mx = M.max(axis=1, keepdims=True)
    return (M - mn) / (mx - mn + 1e-9)

def slices_5(text: str):
    t = (text or "").strip()
    n = len(t)
    if n == 0:
        return [""] * 5
    a, b, c = 0, n//3, 2*n//3
    w = max(1, int(n * 0.4))
    m0 = max(0, (n - w)//2)
    return [t, t[a:b], t[b:c], t[c:n], t[m0:m0+w]]

def agg_top2(scores_list_5: List[np.ndarray], w1: float, w2: float) -> np.ndarray:
    S = np.stack(scores_list_5, axis=0)            # (5,Q,B)
    top2 = np.partition(S, kth=-2, axis=0)[-2:]    # (2,Q,B)
    t1 = np.maximum(top2[0], top2[1])
    t2 = np.minimum(top2[0], top2[1])
    return w1 * t1 + w2 * t2


# =========================
# MMR
# =========================
def mmr_pick(pool_idx: List[int], rel: np.ndarray, sim_dd: np.ndarray, k: int, lam: float) -> List[int]:
    selected: List[int] = []
    used = set()
    pool = list(pool_idx)

    while len(selected) < k and pool:
        if not selected:
            i = max(pool, key=lambda x: float(rel[x]))
        else:
            sel = np.array(selected, dtype=int)
            max_sim = sim_dd[pool][:, sel].max(axis=1)
            scores = lam * rel[pool] - (1 - lam) * max_sim
            i = pool[int(np.argmax(scores))]
        selected.append(int(i))
        used.add(int(i))
        pool = [x for x in pool if x not in used]
    return selected

def select_candidates(score_row: np.ndarray,
                      order_row: np.ndarray,
                      pool_n: int,
                      base_sim_dd: np.ndarray,
                      top_k: int,
                      fix_top: int,
                      lam: float) -> List[int]:
    fix_top = int(max(0, min(fix_top, top_k)))
    fixed = order_row[:fix_top].astype(int).tolist()

    pool = order_row[:pool_n].astype(int).tolist()
    pool_set = set(pool)
    pool_set.update(fixed)
    pool_list = [int(x) for x in pool_set]

    picked = fixed[:]
    if len(picked) < top_k:
        rest = mmr_pick(
            [x for x in pool_list if x not in set(picked)],
            score_row,
            base_sim_dd,
            top_k - len(picked),
            lam,
        )
        picked.extend(rest)

    if len(picked) < top_k:
        used = set(picked)
        for x in order_row.tolist():
            x = int(x)
            if x not in used:
                picked.append(x)
                used.add(x)
            if len(picked) >= top_k:
                break

    return picked[:top_k]

def export_candidates_csv(path: Path,
                          scores_qb: np.ndarray,
                          pool_n: int,
                          sim_dd: np.ndarray,
                          q_ids: List[int],
                          base_ids: np.ndarray,
                          K: int):
    orders = [np.argsort(-scores_qb[i]).astype(np.int32) for i in range(len(q_ids))]
    rows = []
    for i, qid in enumerate(q_ids):
        picked = select_candidates(
            score_row=scores_qb[i],
            order_row=orders[i],
            pool_n=pool_n,
            base_sim_dd=sim_dd,
            top_k=K,
            fix_top=FIX_TOP,
            lam=MMR_LAMBDA,
        )
        row = {"id": int(qid)}
        for j, x in enumerate(picked):
            row[f"cand{j+1}"] = int(base_ids[int(x)])
        rows.append(row)

    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")
    print(f"[OK] wrote -> {path}")


# =========================================================
# sentence-transformers import（握りつぶさない）
# =========================================================
def import_sentence_transformers():
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer
    except Exception as e:
        raise RuntimeError(
            "sentence-transformers の import に失敗しました。\n"
            "まず以下を確認:\n"
            "  1) python -c \"import torch; print(torch.__version__)\" が通る\n"
            "  2) python -c \"from sentence_transformers import SentenceTransformer\" が通る\n"
            "  3) torch DLLエラーが出るなら torch をCPU版で入れ直す\n"
            f"\n--- original error ---\n{e}"
        ) from e


def main():
    SentenceTransformer = import_sentence_transformers()

    # 入力ファイルの存在チェック
    if not Path(BASE_TSV).exists():
        raise FileNotFoundError(f"BASE_TSV not found: {BASE_TSV}")
    if not Path(QUERY_TSV).exists():
        raise FileNotFoundError(f"QUERY_TSV not found: {QUERY_TSV}")

    base_df  = pd.read_csv(BASE_TSV, sep="\t")
    query_df = pd.read_csv(QUERY_TSV, sep="\t")

    # 必須列チェック
    for col in ["id", "title", "story"]:
        if col not in base_df.columns:
            raise ValueError(f"base_stories.tsv に列 '{col}' がありません。columns={list(base_df.columns)}")
    for col in ["id", "story"]:
        if col not in query_df.columns:
            raise ValueError(f"query tsv に列 '{col}' がありません。columns={list(query_df.columns)}")

    base_ids       = base_df["id"].astype(int).to_numpy()
    base_texts_raw = (base_df["title"].astype(str) + "\n" + base_df["story"].astype(str)).map(norm_story).tolist()

    q_ids       = query_df["id"].astype(int).tolist()
    q_texts_raw = query_df["story"].astype(str).map(norm_story).tolist()

    # device
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        device = "cpu"

    print(f"[INFO] device={device}")
    print(f"[INFO] HF cache dir={HF_CACHE_DIR}")

    # =========================================================
    # (1) MMR用 sim_dd
    # =========================================================
    sim_embedder = SentenceTransformer(SIM_MODEL, device=device)
    base_emb_sim = sim_embedder.encode(
        base_texts_raw,
        batch_size=EMB_BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    base_emb_sim = np.asarray(base_emb_sim, dtype=np.float32)
    sim_dd = base_emb_sim @ base_emb_sim.T  # (B,B)

    # =========================================================
    # (2) mixスコア用 embedding（Ruri）
    # =========================================================
    embedder = SentenceTransformer(EMB_MODEL, device=device)

    base_texts = [DOC_PREFIX + t for t in base_texts_raw]
    base_emb = embedder.encode(
        base_texts,
        batch_size=EMB_BATCH_SIZE,
        normalize_embeddings=EMB_NORMALIZE,
        show_progress_bar=True,
    )
    base_emb = np.asarray(base_emb, dtype=np.float32)

    # --- TFIDF/BM25 ---
    bm25 = BM25Okapi([simple_tokenize(t) for t in base_texts_raw])
    tfidf = TfidfVectorizer(analyzer="char", ngram_range=(2, 5))
    Xb = normalize(tfidf.fit_transform(base_texts_raw))

    text_slices: List[np.ndarray] = []
    emb_slices: List[np.ndarray] = []

    # 5スライスでスコア作成
    for j in range(5):
        q_slice_raw = [slices_5(t)[j] for t in q_texts_raw]

        # lex slice
        Xq = normalize(tfidf.transform(q_slice_raw))
        S_char = (Xq @ Xb.T).toarray().astype(np.float32)
        S_bm25 = np.vstack([bm25.get_scores(simple_tokenize(q)) for q in q_slice_raw]).astype(np.float32)
        lex = (W_CHAR * row_minmax(S_char) + W_BM25 * row_minmax(S_bm25)).astype(np.float32)
        text_slices.append(lex)

        # emb slice（Ruri + prefix）
        q_slice = [QUERY_PREFIX + s for s in q_slice_raw]
        q_emb = embedder.encode(
            q_slice,
            batch_size=EMB_BATCH_SIZE,
            normalize_embeddings=EMB_NORMALIZE,
            show_progress_bar=True,
        )
        q_emb = np.asarray(q_emb, dtype=np.float32)
        emb = (q_emb @ base_emb.T).astype(np.float32)
        emb_slices.append(row_minmax(emb).astype(np.float32))

    text_agg = agg_top2(text_slices, w1=TOP2_W1, w2=TOP2_W2)
    emb_agg  = agg_top2(emb_slices,  w1=TOP2_W1, w2=TOP2_W2)
    mix_agg  = (W_LEX * text_agg + W_EMB * emb_agg).astype(np.float32)

    # top20候補をCSV出力（MMRあり）
    export_candidates_csv(
        OUT_CSV,
        mix_agg,
        POOL_MIX,
        sim_dd,
        q_ids,
        base_ids,
        K=TOP_K,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(1)
