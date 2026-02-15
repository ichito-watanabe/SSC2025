# 混合作品元ネタ推定システム — 実行手順

本リポジトリは、与えられた物語テキストに対して元ネタ作品候補を検索・再ランキングし、LLM による推論結果を多数決で統合して最終提出ファイルを生成するシステムです。

提出用再現環境での実行手順を以下に示します。

---

# 動作環境

- OS: Windows
- Python: 3.10
- 環境管理: conda
- GPU: 不要（CPUのみで動作）
- 依存ライブラリ: requirements.txt に記載

---

# 環境構築

## 1. conda 環境の作成

```powershell
conda create -n SSC2025 python=3.10 -y
conda activate SSC2025
```

## 2. 依存関係のインストール

```powershell
python -m pip install -r requirements.txt
```

---

# 入力データ配置

以下のファイルを `input/` フォルダに配置してください。

```
input/
  base_stories.tsv
  fiction_stories_test.tsv
```

---

# 実行手順

## Step 1: 候補作品の絞り込み
今回は25個に絞り込みました
```powershell
python 1_rerank.py
```

### 出力

```
out/cand/test_top25_candidates.csv
```

各クエリに対して候補作品25件を抽出します。

---

## Step 2: プロンプト生成
1件ずつ行ったので340ファイル出力されます
```powershell
python 2_prompts_gen.py
```

### 入力

```
out/cand/test_top25_candidates.csv
```

### 出力

```
out/prompts/prompt_XXXX.txt
```

問題ごとの LLM 用プロンプト（全件分）が生成されます。

---

## Step 3: Gemini API による推論

APIキーを環境変数として設定してから実行してください。

### APIキー設定（PowerShell）

```powershell
$env:GEMINI_API_KEY="YOUR_API_KEY"
```

### 実行

```powershell
python 3_gemini_api.py --out api_txt\gemini_full_outputs_1.txt
```

### 出力

```
out/api_txt/gemini_full_outputs_1.txt
```

※ 推論の安定化のため、複数回実行して複数の出力ファイルを作成します。

---

## Step 4: 推論結果からID抽出

Gemini 出力テキストから予測 ID を抽出し、CSV形式に変換します。  
ID抽出用スクリプトを使用してください。

### 出力例

```
out/extract/run1.csv
out/extract/run2.csv
out/extract/run3.csv
```

---

## Step 5: 多数決アンサンブル

```powershell
python 4_ans.py
```

### 入力

```
out/*.csv
```

### 出力

```
submission/.csv
```

複数回の推論結果を多数決で統合し、最終提出ファイルを生成します。

---

# フォルダ構成（想定）

```
input/
out/
  cand/
  prompts/
  extract/
  api_txt/
submission/
```

---

# 再現性に関する注意

- GPUは不要です
- 候補生成と再ランキングは決定論的です
- LLM API 推論は確率的出力のため複数回実行し多数決で安定化しています
---

# APIキーについて

以下の環境変数を実行時に設定してください。

```
GEMINI_API_KEY
```

提出物にはAPIキーを含めないでください。

---

# 出力物

最終出力：

```
submission.csv
```

コンペ提出形式に合わせたファイルが生成されます。