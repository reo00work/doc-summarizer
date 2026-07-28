#!/usr/bin/env python3
"""
doc-summarizer/api/index.py
Vercel Python Runtime向けエントリーポイント。

server.py（ローカル実行用: ThreadingHTTPServerで起動）と同じロジックを、
Vercelのサーバーレス関数として動かすための薄いラッパー。

Vercelの Python Runtime は、api/配下のファイルに
`BaseHTTPRequestHandler` を継承した `handler` という名前のクラスを
置くと、そのままサーバーレス関数としてルーティングする仕様
（1リクエスト = 1関数呼び出し。コンテナは複数リクエストで再利用されうる）。

ロジック本体（map_reduce_summarize/_llm_summarize_anthropic）は
summarize.py をそのまま import して再利用する。summarize.py 自体は無変更。
"""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler
from pathlib import Path

# api/ の1つ上（doc-summarizer/ ディレクトリ）を sys.path に追加し、
# 同ディレクトリの summarize.py をそのまま import できるようにする。
# server.py の `sys.path.insert(0, str(BASE))` と同じ考え方。
BASE = Path(__file__).parent.parent
sys.path.insert(0, str(BASE))

from summarize import (  # noqa: E402
    _llm_summarize_anthropic,
    map_reduce_summarize,
)


def summarize_text(text: str, chunk_size: int = 800) -> tuple[dict, str, int]:
    """server.py と同一ロジック（summarize.py の summarize_file() と同じモード選択）。"""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    result = None
    mode = "local-fallback"

    if api_key:
        result = _llm_summarize_anthropic(text, api_key, chunk_size=min(chunk_size * 2, 2000))
        if result:
            mode = "claude-api"

    if result is None:
        result = map_reduce_summarize(text, chunk_size=chunk_size)

    return result, mode, len(text)


def answer_summarize(text: str) -> tuple[int, dict]:
    """POST /summarize のロジック本体。(HTTPステータス, レスポンスdict) を返す。"""
    text = (text or "").strip()
    if not text:
        return 400, {"error": "テキストを入力してください。"}

    result, mode, char_count = summarize_text(text)
    return 200, {
        "final_summary": result["final_summary"],
        "key_points": result.get("key_points", []),
        "chunks_processed": result["chunks_processed"],
        "mode": mode,
        "char_count": char_count,
    }


def render_index_html() -> bytes:
    html = """<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<title>doc-summarizer — 長文要約デモ</title>
<style>
  body { font-family: -apple-system, "Hiragino Sans", sans-serif; max-width: 720px; margin: 40px auto; padding: 0 16px; background: #f7f7f8; }
  h1 { font-size: 18px; }
  p.lead { color: #555; font-size: 14px; }
  textarea { width: 100%; height: 220px; padding: 10px; border: 1px solid #ccc; border-radius: 6px; box-sizing: border-box; font-size: 14px; }
  button { margin-top: 10px; padding: 10px 18px; border: none; border-radius: 6px; background: #2d6cdf; color: #fff; cursor: pointer; }
  button:disabled { background: #999; cursor: default; }
  #result { margin-top: 20px; background: #fff; border: 1px solid #ddd; border-radius: 8px; padding: 16px; display: none; }
  #result.error { border-color: #d33; color: #d33; }
  .meta { font-size: 12px; color: #666; margin-bottom: 10px; }
  .summary { white-space: pre-wrap; line-height: 1.7; margin-bottom: 12px; }
  ul.points { margin: 0; padding-left: 20px; }
  .demo-intro { background: #eef4ff; border: 1px solid #cfe0ff; border-radius: 8px; padding: 12px 16px; margin-bottom: 16px; font-size: 13px; line-height: 1.7; color: #333; }
  .demo-intro dt { font-weight: bold; margin-top: 8px; }
  .demo-intro dt:first-child { margin-top: 0; }
  .demo-intro dd { margin: 0 0 2px 0; }
</style>
</head>
<body>
<h1>doc-summarizer デモ — 長文を貼り付けて要約</h1>
<div class="demo-intro">
  <dl>
    <dt>想定シーン</dt>
    <dd>会議議事録や技術記事・調査レポートなど、長い文書を都度読み込む時間がない担当者が、要点だけ先に把握したい場面を想定しています。</dd>
    <dt>読み込んでいるデータ</dt>
    <dd>このページはテキストエリアに貼り付けた文章を要約します。リポジトリには試せる例として、AI要約技術を解説した記事（sample/article_01.txt・約6,800字）と、新規事業開発会議の議事録（sample/meeting_minutes_01.txt・約5,500字）を同梱しています。下の入力欄にその内容をコピー＆ペーストして「要約する」を押すと、実際の要約結果を確認できます。</dd>
    <dt>見てほしいポイント</dt>
    <dd>長文はコンテキスト上限を超えないようチャンクに分割し、各チャンクを要約してから統合する map-reduce 方式で処理します。ANTHROPIC_API_KEY未設定時はTF-IDFベースの抽出要約（外部API不要・ゼロ依存）で動作し、設定時はClaude Haikuによる生成要約に自動で切り替わります。</dd>
  </dl>
</div>
<p class="lead">議事録・技術記事・報告書などのテキストを貼り付けて「要約する」を押してください。ANTHROPIC_API_KEY未設定時はローカルのTF-IDF抽出要約、設定時はClaude APIによる生成要約に自動で切り替わります。</p>
<textarea id="text" placeholder="ここに要約したいテキストを貼り付けてください"></textarea>
<br>
<button type="button" id="send">要約する</button>
<div id="result"></div>
<script>
const textEl = document.getElementById('text');
const send = document.getElementById('send');
const resultEl = document.getElementById('result');

send.addEventListener('click', async () => {
  const text = textEl.value.trim();
  if (!text) return;
  send.disabled = true;
  resultEl.style.display = 'none';
  resultEl.classList.remove('error');
  try {
    const res = await fetch('/summarize', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text})
    });
    const data = await res.json();
    if (!res.ok) {
      resultEl.classList.add('error');
      resultEl.textContent = data.error || '要約に失敗しました。';
      resultEl.style.display = 'block';
      return;
    }
    const points = (data.key_points || []).map(p => `<li>${p}</li>`).join('');
    resultEl.innerHTML = `
      <div class="meta">文字数 ${data.char_count.toLocaleString()} / 処理チャンク数 ${data.chunks_processed} / モード ${data.mode}</div>
      <div class="summary">${data.final_summary}</div>
      ${points ? `<ul class="points">${points}</ul>` : ''}
    `;
    resultEl.style.display = 'block';
  } catch (err) {
    resultEl.classList.add('error');
    resultEl.textContent = '通信エラーが発生しました。サーバーが起動しているか確認してください。';
    resultEl.style.display = 'block';
  } finally {
    send.disabled = false;
  }
});
</script>
</body>
</html>
"""
    return html.encode("utf-8")


class handler(BaseHTTPRequestHandler):
    """Vercel Python Runtime が呼び出すエントリークラス（クラス名は固定で `handler`）。"""

    def log_message(self, fmt, *args):
        pass

    def _write_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = render_index_html()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path != "/summarize":
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", 0) or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            payload = {}
        text = payload.get("text", "") if isinstance(payload, dict) else ""
        status, result = answer_summarize(text)
        self._write_json(status, result)
