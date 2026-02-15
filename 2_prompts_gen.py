# make_prompts_topk_per_fiction.py
# -*- coding: utf-8 -*-

from pathlib import Path
import csv

# ===== 設定 =====
BASE_TSV     = "input/base_stories.tsv"                 # id, category, title, story
FICTIONS_TSV = "input/fiction_stories_test.tsv"         # fiction_id,text  or id,story
CAND_CSV     = "out/cand/test_top25_candidates.csv"    # id, cand1..cand20

OUTPUT_DIR = "out/prompts"
Path(OUTPUT_DIR).mkdir(exist_ok=True)
# 候補数（cand1..candK）
TOP_K = 25

# ===== 固定プロンプト（候補はこの後に差し込む） =====
BASE_PROMPT = """あなたは「混合作品（2作品合成）の元ネタ同定」専門の分析器です。
次のルールを厳守してください。

【絶対ルール】
- 各Fictionは Candidates から「ちょうど2作品」だけで構成される。
- Candidates 以外の作品を選ぶのは禁止。
- 出力は必ず2つのIDのみ（1つ/3つ/同一ID2回は禁止）。
- 直感で決めない。本文の具体描写と Candidates の具体描写で照合して決める。

【やり方（必須）】
Step 0) 先に“混合の証拠”を探す
- Fiction本文から「明らかに別系統の要素」を2系統見つけ、A系/B系としてメモする。
  例）舞台/ジャンル/目的/能力/組織/時代/テック/宗教/儀式/口調など。

Step 1) 要素抽出（最大6）
- Fictionから特徴的要素を最大6個、短く列挙する。
- 各要素の末尾に [A] または [B] を必ず付ける（どちら由来か決め打ちする）。

Step 2) 候補の当たり付け（比較）
- Candidates を見て、[A] を最も説明できる候補を1つ選ぶ（ID_A）。
- Candidates を見て、[B] を最も説明できる候補を1つ選ぶ（ID_B）。
- 「似てるから」ではなく、要素と一致する箇所がある候補を優先。

Step 3) 根拠（引用は厳格に）
- Fiction本文から根拠引用を各1〜2個だけ抜き出す（短いフレーズ）。
- その引用が Candidates のどの要素（タイトル/あらすじの内容）に対応するかを一言で書く。
  ※Candidatesの文章を長引用するのは禁止（要点だけ言語化）。

Step 4) 最終検証（入れ替え条件）
- [A]要素の大半がID_Aで説明でき、[B]要素の大半がID_Bで説明できるか確認。
- 片方の候補で両方の要素を無理やり説明している場合は失格 → 入れ替えて再選定。

【出力形式（厳守）】
Fiction {ID}: {ID_A}, {ID_B}
根拠A:
- 「Fiction引用」 → Candidates側の対応点（短く）
根拠B:
- 「Fiction引用」 → Candidates側の対応点（短く）

※余計な前置き/まとめ/雑談は禁止。これだけ。

"""


# ===== I/O utils =====
def read_tsv_dict(path: str):
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for r in reader:
            if not any((v or "").strip() for v in r.values()):
                continue
            rows.append({k: (v or "").strip() for k, v in r.items()})
    if not rows:
        raise ValueError(f"TSVが空: {path}")
    return rows

def read_csv_dict(path: str):
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            if not any((v or "").strip() for v in r.values()):
                continue
            rows.append({k: (v or "").strip() for k, v in r.items()})
    if not rows:
        raise ValueError(f"CSVが空: {path}")
    return rows

def normalize_id(x: str) -> int:
    x = (x or "").strip()
    if x == "":
        raise ValueError("idが空です")
    return int(float(x))  # "1.0" みたいなのも吸収

def read_fictions(fiction_rows):
    fictions = []
    for r in fiction_rows:
        fid = r.get("fiction_id") or r.get("id") or r.get("FictionID") or ""
        text = r.get("text") or r.get("story") or r.get("Text") or ""
        fid = (fid or "").strip()
        text = (text or "").strip()
        if not fid or not text:
            raise ValueError(f"Fictionsに必須列欠損: fiction_id(or id) / text(or story) が空: {r}")
        fictions.append((normalize_id(fid), text))
    return fictions


# ===== Candidates: baseを辞書化（id -> info） =====
base_rows = read_tsv_dict(BASE_TSV)
base_map = {}
for r in base_rows:
    if not r.get("id") or not r.get("title") or not r.get("story"):
        raise ValueError(f"base_stories.tsv 必須列欠損: {r}")
    bid = normalize_id(r["id"])
    base_map[bid] = {
        "id": bid,
        "category": (r.get("category") or "").strip(),
        "title": r["title"].strip(),
        "story": r["story"].strip(),
    }

# ===== Fictions =====
fiction_rows = read_tsv_dict(FICTIONS_TSV)
fictions = read_fictions(fiction_rows)

# ===== topK候補CSVを読み、fiction_id -> [base_id...] を作る =====
cand_rows = read_csv_dict(CAND_CSV)
cand_map = {}
for r in cand_rows:
    qid = normalize_id(r.get("id", ""))
    ids = []
    for j in range(1, TOP_K + 1):
        key = f"cand{j}"
        v = (r.get(key) or "").strip()
        if v == "":
            continue
        ids.append(normalize_id(v))
    if not ids:
        raise ValueError(f"候補が空: id={qid}")
    cand_map[qid] = ids

# ===== fictionごとにprompt生成（1件ずつ） =====
missing = 0
for fid, text in fictions:
    if fid not in cand_map:
        print(f"[WARN] fiction id={fid} が候補CSVに無い -> スキップ")
        missing += 1
        continue

    # 候補作品だけをCandidatesとして列挙（“元ネタしか書かない”）
    cand_ids = cand_map[fid]
    lines = ["【Candidates】（このFictionに対する候補：上位のみ）"]
    for bid in cand_ids:
        info = base_map.get(bid)
        if info is None:
            raise ValueError(f"base_stories.tsv に候補IDが見つからない: fiction id={fid} cand base id={bid}")

        title = info["title"]
        cat = info["category"]
        story = info["story"]

        if cat:
            lines.append(f"ID {bid}: {title}（{cat}）")
        else:
            lines.append(f"ID {bid}: {title}")
        lines.append(f"あらすじ: {story}")
        lines.append("")

    candidates_block = "\n".join(lines).strip()

    fiction_block = f"【Fiction】\n\nFiction {fid}:\n{text}"

    prompt = (
        BASE_PROMPT
        + "\n＝＝＝＝＝＝＝＝＝＝＝＝＝＝＝＝＝＝＝＝\n"
        + candidates_block
        + "\n＝＝＝＝＝＝＝＝＝＝＝＝＝＝＝＝＝＝＝＝\n"
        + fiction_block
        + "\n"
    )

    out_path = Path(OUTPUT_DIR) / f"prompt_{fid:04d}.txt"
    out_path.write_text(prompt, encoding="utf-8")

print(f"生成完了: {len(fictions) - missing} 件 -> {OUTPUT_DIR}/prompt_****.txt  (missing={missing})")
