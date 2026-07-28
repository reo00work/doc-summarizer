"""
doc-summarizer/tests/test_summarize.py
summarize.py の split_into_chunks/_tokenize/_tfidf_scores/extractive_summarize/
extract_key_points/map_reduce_summarize を検証する。

外部API・ネットワーク依存のない純粋関数のみを対象とする。
_llm_summarize_anthropic（ANTHROPIC_API_KEY使用）は対象外。

実行方法:
    python3 -m unittest discover -s doc-summarizer/tests -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from summarize import (  # noqa: E402
    _tfidf_scores,
    _tokenize,
    extract_key_points,
    extractive_summarize,
    map_reduce_summarize,
    split_into_chunks,
)


class SplitIntoChunksTest(unittest.TestCase):
    def test_empty_string_returns_list_with_empty_string(self):
        self.assertEqual(split_into_chunks(""), [""])

    def test_text_within_max_chars_returns_single_chunk(self):
        text = "文1。文2。文3。"
        self.assertEqual(split_into_chunks(text, max_chars=800), [text])

    def test_text_exceeding_max_chars_splits_with_sentence_overlap(self):
        text = "文0。文1。文2。文3。文4。"
        chunks = split_into_chunks(text, max_chars=7, overlap_sents=1)
        self.assertEqual(
            chunks,
            ["文0。文1。", "文1。文2。", "文2。文3。", "文3。文4。"],
        )
        # 隣接チャンクは1文分オーバーラップする
        self.assertTrue(chunks[1].startswith("文1。"))
        self.assertTrue(chunks[0].endswith("文1。"))

    def test_exact_boundary_length_does_not_trigger_split(self):
        # ちょうど max_chars と同じ長さ（>ではなく>=なので分割されない）
        text = "文0。文1。"
        self.assertEqual(len(text), 6)
        self.assertEqual(split_into_chunks(text, max_chars=6), [text])

    def test_single_oversized_sentence_kept_as_its_own_chunk(self):
        # 1文だけでmax_charsを超える場合でも、そのまま1チャンクとして扱う
        big_sentence = "あ" * 20 + "。"
        self.assertEqual(split_into_chunks(big_sentence, max_chars=5), [big_sentence])


class TokenizeTest(unittest.TestCase):
    def test_contiguous_japanese_run_becomes_single_token(self):
        # ひらがな・カタカナ・漢字は区切りなく連続するため1トークンにまとまる
        self.assertEqual(_tokenize("これはテストです"), ["これはテストです"])

    def test_space_separated_english_and_japanese_are_split(self):
        self.assertEqual(_tokenize("AI と 機械学習"), ["AI", "機械学習"])

    def test_single_character_token_is_dropped(self):
        self.assertEqual(_tokenize("a"), [])

    def test_empty_string_returns_empty_list(self):
        self.assertEqual(_tokenize(""), [])

    def test_punctuation_and_symbols_are_stripped(self):
        self.assertEqual(_tokenize("cats, dogs!"), ["cats", "dogs"])


class TfidfScoresTest(unittest.TestCase):
    def test_empty_list_returns_empty_list(self):
        self.assertEqual(_tfidf_scores([]), [])

    def test_sentence_with_no_tokens_gets_zero_score(self):
        self.assertEqual(_tfidf_scores(["。！？"]), [0.0])

    def test_single_sentence_single_token_score(self):
        scores = _tfidf_scores(["犬猫"])
        self.assertEqual(len(scores), 1)
        self.assertAlmostEqual(scores[0], 0.2, places=9)

    def test_short_unique_sentences_outscore_a_long_shared_vocab_sentence(self):
        # 短文2つ("xy."/"zz.")はそれぞれ固有語のためスコアが同値になり、
        # 8語からなる長文("cd ef...")は平均化により両者より低くなる
        scores = _tfidf_scores(["xy.", "cd ef gh ij kl mn op qr.", "zz."])
        self.assertEqual(scores[0], scores[2])
        self.assertGreater(scores[0], scores[1])


class ExtractiveSummarizeTest(unittest.TestCase):
    def test_returns_original_text_unchanged_when_sentence_count_within_limit(self):
        text = "文1。文2。"
        self.assertEqual(extractive_summarize(text, n_sentences=3), text)

    def test_exact_boundary_sentence_count_equals_n_sentences_returns_original(self):
        text = "文1。文2。文3。"
        self.assertEqual(extractive_summarize(text, n_sentences=3), text)

    def test_empty_string_returns_empty_string(self):
        self.assertEqual(extractive_summarize("", n_sentences=3), "")

    def test_picks_top_scoring_sentence_among_three(self):
        # "xy."と"zz."が同点最高スコア、安定ソートで先勝ちする"xy."が選ばれる
        text = "xy. cd ef gh ij kl mn op qr. zz."
        result = extractive_summarize(text, n_sentences=1)
        self.assertEqual(result, "xy.。")


class ExtractKeyPointsTest(unittest.TestCase):
    def test_empty_string_returns_empty_list(self):
        self.assertEqual(extract_key_points("", n=5), [])

    def test_punctuation_only_sentence_still_counted_as_one_point(self):
        # strip()は空白のみを除去するため、句読点のみの文もセンテンスとして残る
        self.assertEqual(extract_key_points("。", n=5), ["。"])

    def test_returns_points_ranked_by_score_descending(self):
        text = "xy. cd ef gh ij kl mn op qr. zz."
        result = extract_key_points(text, n=2)
        self.assertEqual(result, ["xy.", "zz."])

    def test_n_larger_than_sentence_count_returns_all_ranked(self):
        text = "xy. cd ef gh ij kl mn op qr. zz."
        result = extract_key_points(text, n=10)
        self.assertEqual(len(result), 3)
        self.assertEqual(set(result), {"xy.", "cd ef gh ij kl mn op qr.", "zz."})


class MapReduceSummarizeTest(unittest.TestCase):
    def test_short_text_produces_single_chunk_result(self):
        result = map_reduce_summarize(
            "こんにちは世界。", chunk_size=800, n_summary_sents=1, n_points=3
        )
        self.assertEqual(result["chunks_processed"], 1)
        self.assertEqual(result["final_summary"], "こんにちは世界。")
        self.assertEqual(result["key_points"], ["こんにちは世界。"])
        self.assertEqual(result["chunk_summaries"], ["こんにちは世界。"])

    def test_result_dict_has_expected_keys(self):
        result = map_reduce_summarize("文1。文2。", chunk_size=800)
        self.assertEqual(
            set(result.keys()),
            {"final_summary", "key_points", "chunks_processed", "chunk_summaries"},
        )

    def test_long_text_produces_chunk_count_matching_split_into_chunks(self):
        text = "文0。文1。文2。文3。文4。"
        expected_chunks = split_into_chunks(text, max_chars=7, overlap_sents=1)
        result = map_reduce_summarize(
            text, chunk_size=7, overlap_sents=1, n_summary_sents=1, n_points=2
        )
        self.assertEqual(result["chunks_processed"], len(expected_chunks))
        self.assertEqual(len(result["chunk_summaries"]), len(expected_chunks))


if __name__ == "__main__":
    unittest.main()
