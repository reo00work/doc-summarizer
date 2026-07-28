"""
doc-summarizer/tests/test_server.py
server.py（summarize.py のロジックを再利用するローカルWeb版）を検証する。

実サーバーをスレッドで起動し、urllib.request で実際にHTTPリクエストを送って
GET / と POST /summarize の応答を確認する（標準ライブラリのみ・新規pip依存なし）。

ANTHROPIC_API_KEY はテスト中は明示的に unset した状態で検証する
（ローカルfallback＝TF-IDF抽出要約のみを通す。実Claude APIは一切呼び出さない）。

実行方法:
    python3 -m unittest discover -s doc-summarizer/tests -v
"""
import json
import os
import sys
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from server import answer_summarize, make_handler, summarize_text  # noqa: E402

SAMPLE_TEXT = (
    "SmartDocは企業内の文書管理・検索・要約を一元化するSaaSプロダクトである。"
    "主なターゲットは中小企業の管理部門とする。特に製造業と士業の反応が良好である。"
    "広告予算は初月50万円を上限に、Google広告とLinkedIn広告を組み合わせる計画である。"
    "価格帯は月額29,800円のスタータープランから79,800円のエンタープライズプランまで用意する。"
    "クローズドβは7月28日に開始し、正式ローンチは9月1日を予定している。"
)


class ServerHTTPTest(unittest.TestCase):
    """実際にHTTPサーバーを起動してエンドツーエンドで検証する。ANTHROPIC_API_KEYは unset のまま。"""

    @classmethod
    def setUpClass(cls):
        cls._env_patcher = mock.patch.dict(os.environ, {}, clear=False)
        cls._env_patcher.start()
        os.environ.pop("ANTHROPIC_API_KEY", None)

        handler = make_handler()
        # port=0 で空きポートをOSに割り当ててもらう（他プロセスとの衝突回避）
        cls.httpd = ThreadingHTTPServer(("localhost", 0), handler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://localhost:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=2)
        cls._env_patcher.stop()

    def _post_summarize(self, text: str) -> tuple[int, dict]:
        data = json.dumps({"text": text}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/summarize",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req) as res:
                return res.status, json.loads(res.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_get_index_returns_html_with_form(self):
        with urllib.request.urlopen(f"{self.base_url}/") as res:
            self.assertEqual(res.status, 200)
            self.assertIn("text/html", res.headers.get("Content-Type", ""))
            body = res.read().decode("utf-8")
        self.assertIn("doc-summarizer", body)
        self.assertIn("<textarea", body)
        self.assertIn("要約する", body)

    def test_summarize_without_api_key_uses_local_fallback(self):
        status, body = self._post_summarize(SAMPLE_TEXT)
        self.assertEqual(status, 200)
        self.assertEqual(body["mode"], "local-fallback")
        self.assertTrue(body["final_summary"])
        self.assertGreaterEqual(body["chunks_processed"], 1)
        self.assertEqual(body["char_count"], len(SAMPLE_TEXT))

    def test_summarize_empty_text_returns_400_validation_error(self):
        status, body = self._post_summarize("")
        self.assertEqual(status, 400)
        self.assertIn("error", body)

    def test_summarize_missing_text_field_returns_400_validation_error(self):
        data = json.dumps({}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/summarize",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req)
        self.assertEqual(ctx.exception.code, 400)

    def test_unknown_path_returns_404(self):
        req = urllib.request.Request(f"{self.base_url}/no-such-path")
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req)
        self.assertEqual(ctx.exception.code, 404)


class SummarizeTextUnitTest(unittest.TestCase):
    """HTTPを介さずロジック単体を検証する。ANTHROPIC_API_KEYは unset のまま。"""

    def setUp(self):
        self._env_patcher = mock.patch.dict(os.environ, {}, clear=False)
        self._env_patcher.start()
        os.environ.pop("ANTHROPIC_API_KEY", None)

    def tearDown(self):
        self._env_patcher.stop()

    def test_summarize_text_returns_local_fallback_mode(self):
        result, mode, char_count = summarize_text(SAMPLE_TEXT)
        self.assertEqual(mode, "local-fallback")
        self.assertEqual(char_count, len(SAMPLE_TEXT))
        self.assertIn("final_summary", result)
        self.assertIn("key_points", result)

    def test_answer_summarize_returns_expected_keys(self):
        status, body = answer_summarize(SAMPLE_TEXT)
        self.assertEqual(status, 200)
        self.assertEqual(
            set(body.keys()),
            {"final_summary", "key_points", "chunks_processed", "mode", "char_count"},
        )

    def test_answer_summarize_blank_text_is_validation_error(self):
        status, body = answer_summarize("   ")
        self.assertEqual(status, 400)
        self.assertIn("error", body)


if __name__ == "__main__":
    unittest.main()
