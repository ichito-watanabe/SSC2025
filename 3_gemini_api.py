# run_gemini_dump_all_responses_resume_timeout.py
# -*- coding: utf-8 -*-

import os
import re
import time
import argparse
from pathlib import Path
import multiprocessing as mp
from typing import Tuple

MODEL = "models/gemini-3-flash-preview"
PROMPT_DIR = Path("out/prompts")

RETRY = 3
SLEEP = 5
CALL_TIMEOUT_SEC = 600

TAIL_BYTES = 200_000
SEP = "=" * 80

REPEAT_SAME_PROMPT = 1
TEMP = 1.0


# =========================
# resume用（成功分だけ進めたいので "FILE:" を成功時にのみ書く）
# =========================
def find_last_done(out_file: Path) -> int:
    if not out_file.exists():
        return 0

    data = out_file.read_bytes()
    tail = data[-TAIL_BYTES:]
    text = tail.decode("utf-8", errors="ignore")

    matches = list(re.finditer(r"FILE:\s*prompt_(\d+)\.txt", text))
    if not matches:
        return 0
    return int(matches[-1].group(1))


# =========================
# エラー分類
# =========================
_FATAL_PATTERNS = [
    r"403\s+PERMISSION_DENIED",
    r"CONSUMER_SUSPENDED",
    r"has been suspended",
    r"401\s+UNAUTHENTICATED",
    r"API key not valid",
    r"permission denied",
    # quota が0のときなど、待っても復帰しない可能性が高いので停止寄り
    r"Quota exceeded.*limit:\s*0",
]

def is_fatal_error(err: str) -> bool:
    if not err:
        return False
    s = err.lower()
    for pat in _FATAL_PATTERNS:
        if re.search(pat.lower(), s):
            return True
    return False


# =========================
# worker
# =========================
def _worker_generate(prompt: str, api_key: str, model: str, temp: float, repeat: int, q: mp.Queue):
    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        contents = [prompt] * max(1, int(repeat))

        resp = client.models.generate_content(
            model=model,
            contents=contents,
            config={"temperature": float(temp)},
        )

        text = (resp.text or "").strip()
        q.put({"ok": True, "text": text})

    except Exception as e:
        q.put({"ok": False, "err": repr(e)})


def generate_with_timeout(prompt: str, api_key: str, timeout_sec: int) -> Tuple[str, str]:
    q: mp.Queue = mp.Queue()

    p = mp.Process(
        target=_worker_generate,
        args=(prompt, api_key, MODEL, TEMP, REPEAT_SAME_PROMPT, q),
        daemon=True,
    )
    p.start()
    p.join(timeout=timeout_sec)

    if p.is_alive():
        p.terminate()
        p.join(5)
        return "", f"TimeoutError: no response within {timeout_sec}s"

    if q.empty():
        return "", "RuntimeError: worker finished but returned no result"

    msg = q.get()
    if msg.get("ok"):
        return msg.get("text", ""), ""
    return "", msg.get("err", "UnknownError")


# =========================
# main
# =========================
def main():
    mp.freeze_support()

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="gemini_full_outputs.txt", help="output file path")
    parser.add_argument(
        "--errlog",
        type=str,
        default="gemini_errors.txt",
        help="error log path (failed prompts are written here; not counted as done)",
    )
    args = parser.parse_args()

    OUT_BASE_DIR = Path("out/api_txt")
    OUT_BASE_DIR.mkdir(parents=True, exist_ok=True)

    OUT_FILE = OUT_BASE_DIR / Path(args.out).name
    ERR_FILE = OUT_BASE_DIR / Path(args.errlog).name

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY が未設定")

    files = sorted(PROMPT_DIR.glob("prompt_*.txt"))
    if not files:
        raise FileNotFoundError("prompt files not found")

    last_done = find_last_done(OUT_FILE)
    print(f"[RESUME] last_done = {last_done}")
    print(f"[OUT] {OUT_FILE}")
    print(f"[ERR] {ERR_FILE}")
    print("[INFO] Stop anytime with Ctrl+C")

    current_name = None

    try:
        with OUT_FILE.open("a", encoding="utf-8") as out, ERR_FILE.open("a", encoding="utf-8") as errout:
            for i, fp in enumerate(files, 1):
                m = re.search(r"prompt_(\d+)\.txt$", fp.name)
                if not m:
                    continue

                idx = int(m.group(1))
                if idx <= last_done:
                    continue

                current_name = fp.name
                print(f"[{i}/{len(files)}] {current_name}")

                prompt = fp.read_text(encoding="utf-8")

                text = ""
                err = ""

                for t in range(RETRY):
                    text, err = generate_with_timeout(prompt, api_key, CALL_TIMEOUT_SEC)

                    # 成功
                    if text:
                        err = ""
                        break

                    # 致命エラーなら即終了（ここが重要）
                    if is_fatal_error(err):
                        print(f"[FATAL] {current_name}: {err}")
                        errout.write("\n" + SEP + "\n")
                        errout.write(f"FILE: {current_name}\n")
                        errout.write(SEP + "\n\n")
                        errout.write(f"[FATAL]\n{err}\n\n")
                        errout.flush()
                        return  # ★ ここで終了

                    print(f"  retry {t+1}/{RETRY} failed: {err}")
                    time.sleep(2)

                # ---- 成功したときだけ OUT_FILE に書く（＝done扱い）----
                if text:
                    out.write("\n" + SEP + "\n")
                    out.write(f"FILE: {current_name}\n")  # ★成功時のみ
                    out.write(SEP + "\n\n")
                    out.write(text + "\n\n")
                    out.flush()
                else:
                    # ---- 失敗は ERR_FILE に書く（done扱いにしない）----
                    errout.write("\n" + SEP + "\n")
                    errout.write(f"FILE: {current_name}\n")
                    errout.write(SEP + "\n\n")
                    errout.write(f"[ERROR]\n{err}\n\n")
                    errout.flush()

                time.sleep(SLEEP)

    except KeyboardInterrupt:
        print("\n[STOPPED BY USER]")
        if current_name:
            print(f"[INFO] stopped while processing: {current_name}")
        print(f"[INFO] output saved: {OUT_FILE}")
        print(f"[INFO] error  saved: {ERR_FILE}")
        return

    print(f"[OK] resume complete -> {OUT_FILE}")


if __name__ == "__main__":
    main()
