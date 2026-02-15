# ensemble_any_pair_majority_then_elemTop2_else_lastfile.py
# -*- coding: utf-8 -*-

import csv
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional, Set

# =========================
# 入力CSV（何個でもOK）
#   - 最後のファイルが「最終fallback」になる
# =========================
FILES = [
    r"out/extract/gemini_1.csv",
    r"out/extract/gemini_2.csv",
    r"out/extract/gemini_3.csv",
]

OUT_FILE = r"submission/sub1.csv"
# =========================

Pair = Tuple[int, int]


def canon(a: int, b: int) -> Pair:
    return (a, b) if a < b else (b, a)


def load_pair(path: str) -> Dict[int, Pair]:
    """CSVの末尾2列を (id -> canon(a,b)) で読む。ヘッダがあっても ValueError で飛ばす。"""
    d: Dict[int, Pair] = {}
    with open(path, encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        for row in r:
            if not row or len(row) < 3:
                continue
            try:
                i = int(row[0])
                a = int(row[-2])
                b = int(row[-1])
            except ValueError:
                continue
            d[i] = canon(a, b)
    return d


def is_valid_pair(p: Pair) -> bool:
    a, b = p
    return (a != 0) and (b != 0) and (a != b)


def pick_pair_majority_plurality_unique(pairs_valid: List[Pair]) -> Optional[Pair]:
    """
    ペア一致（順不同）を最優先。
    - 有効ペア（0なし・同一IDなし）だけで集計
    - 最頻が2票以上かつ、2位より票が多いときだけ採用（同票は採用しない）
    """
    if not pairs_valid:
        return None

    cnt = Counter(pairs_valid)
    common = cnt.most_common()

    if len(common) == 1:
        p1, f1 = common[0]
        return p1 if f1 >= 2 else None

    (p1, f1) = common[0]
    (_, f2) = common[1]
    if f1 >= 2 and f1 > f2:
        return p1
    return None


def pick_top2_elements(pairs_all: List[Pair]) -> Optional[Pair]:
    """
    単体多数決で上位2つを採用。
    - (0,0) や a==b はカウントしない
    - 同点はIDが小さい方を優先（安定化）
    """
    elems: List[int] = []
    for a, b in pairs_all:
        if a == 0 or b == 0 or a == b:
            continue
        elems.append(a)
        elems.append(b)

    cnt = Counter(elems)
    if len(cnt) < 2:
        return None

    ranked = sorted(cnt.items(), key=lambda x: (-x[1], x[0]))
    top1 = ranked[0][0]

    top2 = None
    for k, _ in ranked[1:]:
        if k != top1:
            top2 = k
            break

    if top2 is None:
        return None
    return canon(top1, top2)


@dataclass
class Stats:
    total: int = 0
    by_pair: int = 0
    by_elem: int = 0
    by_last: int = 0
    by_zero: int = 0


def main():
    if len(FILES) < 1:
        raise RuntimeError("FILES に1つ以上のCSVを入れてください")

    preds = [load_pair(p) for p in FILES]
    last_pred = preds[-1]

    # ★ 存在するidだけ対象（全ファイルの union）
    id_set: Set[int] = set()
    for d in preds:
        id_set.update(d.keys())
    ids = sorted(id_set)

    st = Stats(total=len(ids))

    with open(OUT_FILE, "w", newline="", encoding="utf-8") as f_out:
        w = csv.writer(f_out)

        for i in ids:
            pairs_all: List[Pair] = []
            pairs_valid: List[Pair] = []

            # 全ファイル分集める（そのidが無いファイルはスキップ）
            for d in preds:
                if i not in d:
                    continue
                p = d[i]
                pairs_all.append(p)
                if is_valid_pair(p):
                    pairs_valid.append(p)

            # 1) ペア一致優先
            picked = pick_pair_majority_plurality_unique(pairs_valid)
            if picked is not None:
                w.writerow([i, picked[0], picked[1]])
                st.by_pair += 1
                continue

            # 2) 単体多数決の上位2つ
            picked2 = pick_top2_elements(pairs_all)
            if picked2 is not None:
                w.writerow([i, picked2[0], picked2[1]])
                st.by_elem += 1
                continue

            # 3) それでも決まらないなら「最後のファイル」を採用（有効なら）
            if i in last_pred and is_valid_pair(last_pred[i]):
                p_last = last_pred[i]
                w.writerow([i, p_last[0], p_last[1]])
                st.by_last += 1
                continue

            # 4) 最後も無い/無効なら (0,0)
            w.writerow([i, 0, 0])
            st.by_zero += 1

    decided = st.by_pair + st.by_elem + st.by_last

    print("==== ensemble result ====")
    print("files:", len(FILES))
    print("output ids :", st.total)
    print("decided    :", decided)
    print("  pair majority :", st.by_pair)
    print("  elem top2     :", st.by_elem)
    print("  fallback last :", st.by_last)
    print("  final (0,0)   :", st.by_zero)
    print("saved ->", OUT_FILE)


if __name__ == "__main__":
    main()
