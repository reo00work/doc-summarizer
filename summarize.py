#!/usr/bin/env python3
"""doc-summarizer: map-reduce方式の長文要約（ローカルfallback付き）

APIキーなし → TF-IDFベースの抽出的要約（ゼロ依存・純Python）
ANTHROPIC_API_KEY設定 → Claude API（claude-haiku）でLLM要約
"""

import re
import math
import sys
import os
from collections import Counter


# ---------------------------------------------------------------------------
# チャンク分割
# ---------------------------------------------------------------------------

_SENTENCE_END_RE = re.compile(r'(?<=[。！？\.\!\?])\s*')
_PUNCT_ONLY_RE = re.compile(r'^[。！？\.\!\?、,\s]*$')


def split_sentences(text: str) -> list[str]:
    """文単位で分割する。実際の文書の中に句読点だけの断片（例: 単独の「。」）が
    混ざっていると要約結果に空の箇条書き項目として出てしまうため、他に実質的な
    文がある場合はここで除外する。入力全体が句読点のみの退化ケースでは、
    呼び出し側が空リストで壊れないよう、除外せずそのまま返す。"""
    raw = [s.strip() for s in _SENTENCE_END_RE.split(text.strip()) if s.strip()]
    filtered = [s for s in raw if not _PUNCT_ONLY_RE.match(s)]
    return filtered if filtered else raw


def split_into_chunks(text: str, max_chars: int = 800, overlap_sents: int = 1) -> list[str]:
    """文単位でチャンク分割。直前N文をオーバーラップして文脈をつなぐ。"""
    sentences = split_sentences(text)

    chunks = []
    current: list[str] = []
    current_len = 0

    for sent in sentences:
        if current_len + len(sent) > max_chars and current:
            chunks.append("".join(current))
            # 直前N文を次チャンクの先頭に引き継ぐ（文境界でオーバーラップ）
            carry = current[-overlap_sents:] if len(current) > overlap_sents else current[:]
            current = carry + [sent]
            current_len = sum(len(s) for s in current)
        else:
            current.append(sent)
            current_len += len(sent)

    if current:
        chunks.append("".join(current))

    return chunks if chunks else [text]


# ---------------------------------------------------------------------------
# TF-IDF スコアリング（ローカルfallback）
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> list[str]:
    """句読点を除去して単語トークン（2文字以上）を返す。"""
    return [t for t in re.findall(r"[ぁ-んァ-ン一-龥a-zA-Z0-9]+", text) if len(t) > 1]


def _tfidf_scores(sentences: list[str]) -> list[float]:
    """各文のTF-IDFスコアを計算して返す。短文はペナルティ付き。"""
    if not sentences:
        return []

    doc_freq: Counter = Counter()
    for sent in sentences:
        doc_freq.update(set(_tokenize(sent)))

    n = len(sentences)
    scores = []
    for sent in sentences:
        tokens = _tokenize(sent)
        if not tokens:
            scores.append(0.0)
            continue
        tf = Counter(tokens)
        raw_score = sum(
            (count / len(tokens)) * (math.log((n + 1) / (doc_freq[tok] + 1)) + 1)
            for tok, count in tf.items()
        )
        # 短文（トークン3個以下）にはペナルティ: 情報量が少ない
        length_bonus = min(len(tokens) / 5.0, 1.0)
        scores.append((raw_score / len(tokens)) * length_bonus)

    return scores


def extractive_summarize(text: str, n_sentences: int = 3) -> str:
    """TF-IDFで上位N文を選んで抽出要約。"""
    sents = split_sentences(text)
    if len(sents) <= n_sentences:
        return text

    scores = _tfidf_scores(sents)
    ranked_idx = sorted(range(len(sents)), key=lambda i: -scores[i])
    top_idx = sorted(ranked_idx[:n_sentences])
    return "。".join(sents[i] for i in top_idx) + "。"


def extract_key_points(text: str, n: int = 5) -> list[str]:
    """重要文トップNを箇条書きポイントとして返す。"""
    sents = split_sentences(text)
    if not sents:
        return []
    scores = _tfidf_scores(sents)
    ranked = sorted(zip(sents, scores), key=lambda x: -x[1])
    return [s for s, _ in ranked[:n]]


# ---------------------------------------------------------------------------
# map-reduce 要約（ローカル）
# ---------------------------------------------------------------------------

def map_reduce_summarize(
    text: str,
    chunk_size: int = 800,
    overlap_sents: int = 1,
    n_summary_sents: int = 3,
    n_points: int = 5,
) -> dict:
    """
    1. split: テキストをチャンクに分割
    2. map:   各チャンクを抽出要約
    3. reduce: 統合して最終要約 + 箇条書きポイント
    """
    chunks = split_into_chunks(text, max_chars=chunk_size, overlap_sents=overlap_sents)

    chunk_summaries = [
        extractive_summarize(chunk, n_sentences=n_summary_sents)
        for chunk in chunks
    ]

    combined = "\n".join(chunk_summaries)
    final_summary = extractive_summarize(combined, n_sentences=n_summary_sents)
    key_points = extract_key_points(combined, n=n_points)

    return {
        "final_summary": final_summary,
        "key_points": key_points,
        "chunks_processed": len(chunks),
        "chunk_summaries": chunk_summaries,
    }


# ---------------------------------------------------------------------------
# LLM 要約（ANTHROPIC_API_KEY 設定時）
# ---------------------------------------------------------------------------

def _llm_summarize_anthropic(text: str, api_key: str, chunk_size: int = 2000) -> dict | None:
    """Claude API（Haiku）を使った map-reduce 要約。失敗時は None を返す。"""
    try:
        import anthropic  # type: ignore
    except ImportError:
        print("[INFO] anthropic ライブラリ未インストール → ローカルfallbackへ", file=sys.stderr)
        return None

    try:
        client = anthropic.Anthropic(api_key=api_key)
        chunks = split_into_chunks(text, max_chars=chunk_size)

        # map: 各チャンクを要約
        chunk_summaries = []
        for i, chunk in enumerate(chunks, 1):
            print(f"[INFO] Claude API: チャンク {i}/{len(chunks)} 要約中...", file=sys.stderr)
            msg = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=512,
                messages=[{
                    "role": "user",
                    "content": (
                        "以下のテキストを日本語で3文以内に要約してください。"
                        "重要なポイントを漏らさないこと。\n\n" + chunk
                    ),
                }],
            )
            chunk_summaries.append(msg.content[0].text)

        # reduce: 統合要約
        combined = "\n".join(chunk_summaries)
        print("[INFO] Claude API: 統合要約を生成中...", file=sys.stderr)
        final_msg = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=1024,
            messages=[{
                "role": "user",
                "content": (
                    "以下の要約断片を統合して、全体の要点を3〜5文でまとめてください。"
                    "その後、重要ポイントを箇条書き5点で列挙してください。\n\n" + combined
                ),
            }],
        )

        return {
            "final_summary": final_msg.content[0].text,
            "key_points": [],  # LLM応答に箇条書きが含まれる
            "chunks_processed": len(chunks),
            "chunk_summaries": chunk_summaries,
        }

    except Exception as exc:
        print(f"[警告] Claude API 呼び出し失敗: {exc} → ローカルfallbackへ", file=sys.stderr)
        return None


# ---------------------------------------------------------------------------
# エントリポイント
# ---------------------------------------------------------------------------

def summarize_file(filepath: str, chunk_size: int = 800) -> tuple[dict, str, int]:
    """ファイルを読み込んで要約。(result, mode, char_count) を返す。"""
    with open(filepath, encoding="utf-8") as f:
        text = f.read()

    if not text.strip():
        print("[エラー] ファイルが空です。", file=sys.stderr)
        sys.exit(1)

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    result = None
    mode = "local-fallback"

    if api_key:
        print("[INFO] ANTHROPIC_API_KEY 検出 → Claude API モードで実行", file=sys.stderr)
        result = _llm_summarize_anthropic(text, api_key, chunk_size=min(chunk_size * 2, 2000))
        if result:
            mode = "claude-api"

    if result is None:
        print("[INFO] ローカルfallbackモード（TF-IDF 抽出要約）で実行", file=sys.stderr)
        result = map_reduce_summarize(text, chunk_size=chunk_size)

    return result, mode, len(text)


def _print_result(result: dict, mode: str, text_len: int, filepath: str) -> None:
    sep = "=" * 60
    print(f"\n{sep}")
    print(f"ファイル       : {filepath}")
    print(f"文字数         : {text_len:,} 文字")
    print(f"処理チャンク数 : {result['chunks_processed']}")
    print(f"モード         : {mode}")
    print(f"{sep}\n")

    print("## 要約\n")
    print(result["final_summary"])
    print()

    if result.get("key_points"):
        print("## 重要ポイント\n")
        for i, pt in enumerate(result["key_points"], 1):
            print(f"{i}. {pt}")
        print()

    # ローカルfallback時のみチャンク別要約を表示
    summaries = result.get("chunk_summaries", [])
    if mode == "local-fallback" and len(summaries) > 1:
        print(f"## チャンク別要約（{len(summaries)} チャンク）\n")
        for i, cs in enumerate(summaries, 1):
            print(f"### チャンク {i}\n{cs}\n")


def main() -> None:
    if len(sys.argv) < 2:
        print("使い方: python summarize.py <テキストファイル> [--chunk-size N]", file=sys.stderr)
        print("例:     python summarize.py sample/meeting_minutes_01.txt", file=sys.stderr)
        print("        python summarize.py sample/article_01.txt --chunk-size 600", file=sys.stderr)
        sys.exit(1)

    filepath = sys.argv[1]
    chunk_size = 800

    if "--chunk-size" in sys.argv:
        idx = sys.argv.index("--chunk-size")
        if idx + 1 < len(sys.argv):
            chunk_size = int(sys.argv[idx + 1])

    if not os.path.exists(filepath):
        print(f"[エラー] ファイルが見つかりません: {filepath}", file=sys.stderr)
        sys.exit(1)

    result, mode, text_len = summarize_file(filepath, chunk_size=chunk_size)
    _print_result(result, mode, text_len, filepath)


if __name__ == "__main__":
    main()
