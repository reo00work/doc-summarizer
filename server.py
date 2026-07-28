#!/usr/bin/env python3
"""
doc-summarizer/server.py
doc-summarizer CLI（summarize.py）をブラウザから使える最小Web版にするローカルサーバー。

目的:
  summarize.py はターミナル操作（python3 summarize.py <ファイル>）でしか動かないため、
  非エンジニアのクライアントに議事録・報告書の要約デモを見せられない。
  本サーバーは summarize.py の map-reduce 要約ロジック（ローカルTF-IDF fallback /
  Claude API）をそのまま再利用し、ブラウザのテキストエリアに貼り付けたテキストを
  要約するUIを提供する（ai-me/server.py・mini-rag/server.py と同型）。

依存: 標準ライブラリのみ（http.server）。新規pipパッケージは追加しない。
ANTHROPIC_API_KEY 未設定でも summarize.py と同じローカルfallback（TF-IDF抽出要約）
で動作する。設定時は Claude API（Haiku）に自動切り替わる。

使い方:
    python3 server.py
    python3 server.py --port 8767
    → ブラウザで http://localhost:8767 を開き、テキストを貼り付けて要約する

他プロセス・テストからの利用:
    from server import summarize_text
    result, mode, char_count = summarize_text("要約したいテキスト")
"""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))

from summarize import (  # noqa: E402
    _llm_summarize_anthropic,
    map_reduce_summarize,
)

DEFAULT_PORT = 8767


def summarize_text(text: str, chunk_size: int = 800) -> tuple[dict, str, int]:
    """summarize.py の summarize_file() と同じモード選択ロジックを、
    ファイル読み込みではなく直接渡されたテキストに対して行う。
    （summarize.py 本体は無変更。ここでは入力元の違いだけを吸収するラッパー）
    """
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
</style>
</head>
<body>
<h1>doc-summarizer デモ — 長文を貼り付けて要約</h1>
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


def make_handler():
    """クロージャで束縛する状態がないため store 等は持たないが、
    ai-me/mini-rag と同型のインターフェース（make_handler() が Handler を返す）を維持する。
    """

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass  # 標準エラー出力への毎リクエストログを抑制（動作確認時のノイズ削減）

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

    return Handler


def run(port: int = DEFAULT_PORT) -> None:
    handler = make_handler()
    server = ThreadingHTTPServer(("localhost", port), handler)
    print(f"doc-summarizer Web版を起動しました: http://localhost:{port}")
    print("Ctrl+C で終了します。")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def parse_port(argv: list[str]) -> int:
    port = DEFAULT_PORT
    for i, a in enumerate(argv):
        if a == "--port" and i + 1 < len(argv):
            port = int(argv[i + 1])
    return port


if __name__ == "__main__":
    run(parse_port(sys.argv[1:]))
