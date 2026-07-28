# doc-summarizer — 長文・複数文書の要約デモ

**公開デモ: https://doc-summarizer-jade.vercel.app**

「議事録・技術記事・報告書を自動で要約したい」のポートフォリオ実証。  
**APIキー不要でそのまま動く**。キーがあれば Claude API（Haiku）に自動切り替え。

---

## これは何か

長い文書を「読んで全部理解する」作業を AI に代替させるデモです。  
企業実務での主なユースケース：

| ユースケース | 効果 |
|---|---|
| 会議の議事録（2,000字〜）| 要点3〜5行＋箇条書きポイントに圧縮 |
| 技術記事・市場調査レポート | 読む前の「読む価値判断」を高速化 |
| 契約書・規約の概要把握 | 注目すべき条項の抽出（精読は別途必要） |

---

## アーキテクチャ: map-reduce 要約

長文をそのままLLMに渡せないという制約（コンテキスト上限）への対処として、  
**map-reduce** パターンを採用しています。

```
入力テキスト（長文）
    ↓ [split] チャンク分割（文境界で800字ごと）
  chunk1 | chunk2 | chunk3 | ...
    ↓ [map] 各チャンクを独立して要約
  sum1   | sum2   | sum3   | ...
    ↓ [reduce] 統合要約（全チャンクサマリを再要約）
最終要約 ＋ 重要ポイント箇条書き
```

### 2つのモード

| モード | 動作条件 | 実装 |
|---|---|---|
| **ローカルfallback** | APIキーなし（デフォルト） | TF-IDF抽出要約（純Python・ゼロ依存） |
| **Claude API** | `ANTHROPIC_API_KEY` 設定時 | claude-haiku-4-5 でLLM生成要約 |

どちらも同じCLIで動く。APIキーなしでもデモとして完全に機能する。

---

## ファイル構成

```
doc-summarizer/
├── summarize.py          # メインスクリプト（CLI）
├── sample/
│   ├── meeting_minutes_01.txt   # 架空の社内議事録（約2,100字）
│   └── article_01.txt           # 架空の技術記事（約2,500字）
└── README.md
```

---

## 動かし方

### 前提
- Python 3.9 以上（標準ライブラリのみ。`pip install` 不要）
- Claude API を使う場合のみ `pip install anthropic`

### 基本実行

```bash
# 議事録を要約
python3 summarize.py sample/meeting_minutes_01.txt

# 技術記事を要約
python3 summarize.py sample/article_01.txt

# チャンクサイズを調整（デフォルト800字）
python3 summarize.py sample/article_01.txt --chunk-size 600
```

### Claude APIを使う場合

```bash
export ANTHROPIC_API_KEY="sk-ant-xxxx"
python3 summarize.py sample/meeting_minutes_01.txt
```

### 自分のファイルを渡す

```bash
python3 summarize.py /path/to/your_document.txt
```

---

## Web版（ローカル・依存ライブラリなし）

CLIだと非エンジニアのクライアントには要約デモを見せられないため、ブラウザで
テキストを貼り付けて要約できる最小Webサーバーを同梱している
（`summarize.py` の map-reduce 要約ロジックをそのまま再利用、新規pip依存なし。
`ai-me/server.py`・`mini-rag/server.py` と同型）。

```bash
cd doc-summarizer
python3 server.py
# または任意のポートを指定
python3 server.py --port 8767
```

起動後、ブラウザで `http://localhost:8767` を開くとテキストエリアが表示され、
要約したい文章を貼り付けて「要約する」を押すと最終要約・重要ポイント・処理モードが
表示される。`ANTHROPIC_API_KEY` 未設定ならCLIと同じくローカルfallback（TF-IDF抽出要約）、
設定済みならClaude APIによる生成要約に自動で切り替わる。`Ctrl+C` で停止。

API経由で直接叩く場合（動作確認・自動テスト向け）:

```bash
curl -X POST http://localhost:8767/summarize \
  -H "Content-Type: application/json" \
  -d '{"text": "要約したい文章をここに貼り付ける"}'
```

---

## サンプル出力（ローカルfallbackモード）

```
[INFO] ローカルfallbackモード（TF-IDF 抽出要約）で実行

============================================================
ファイル       : sample/meeting_minutes_01.txt
文字数         : 2,113 文字
処理チャンク数 : 3
モード         : local-fallback
============================================================

## 要約

SmartDocは企業内の文書管理・検索・要約を一元化するSaaSプロダクトであり、
主なターゲットは中小企業の管理部門とする。
特に製造業と士業（税理士・社労士）の反応が良好。
広告予算は初月50万円を上限に、Google広告とLinkedIn広告を組み合わせる計画。

## 重要ポイント

1. SmartDocは企業内の文書管理・検索・要約を一元化するSaaSプロダクト
2. 特に製造業と士業（税理士・社労士）の反応が良好
3. 広告予算は初月50万円、Google広告35万・LinkedIn15万
4. 価格帯：月額29,800円（スタータープラン）〜79,800円（エンタープライズ）
5. クローズドβ：7月28日／正式ローンチ：9月1日

## チャンク別要約（3チャンク）
...（チャンクごとの中間要約）
```

---

## 技術的補足

**ローカルfallbackの仕組み（TF-IDF）**

- TF（Term Frequency）: 文内での単語の出現頻度
- IDF（Inverse Document Frequency）: 文書全体での希少度
- TF × IDF が高い文 = 「この文書特有の重要な内容を含む文」として抽出

短文（情報量が少ない）にはペナルティを付与し、情報密度の高い文を優先する。

**チャンクサイズの目安**

| 文書の種類 | 推奨 chunk-size |
|---|---|
| 議事録・メモ | 600〜800字 |
| 技術記事・報告書 | 800〜1,200字 |
| 長文論文・書籍章 | 1,200〜2,000字 |

---

## このデモが示せること

- map-reduce パターンの実装経験（LLM時代の必須アーキテクチャ）
- APIキー依存ゼロの最小構成（顧客へのデモが即できる）
- LLM切り替えを環境変数で抽象化した設計（本番拡張への接続性）

実際の受注案件では、対象文書の種類・機密レベル・出力形式に応じてカスタマイズします。
