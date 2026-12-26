"""検索の様子を図にするスクリプト(API キー・LLM・ネットワーク不要)。

出力: docs/img/hyde_effect.png
  「質問そのもの」と「HyDE の仮回答」を、それぞれサンプル文書とどれだけ似ているかで比べる。
  文書は検索と同じくチャンクに分け、文書ごとに最も近いチャンクの類似度を描く。
  質問と文書に共通の 2 文字組が無いと、この埋め込みでは類似度がすべて 0 になり、順位が決まらない。
  仮回答は文書と語が重なるので差がつく。ただし、どれだけ差がつくかは仮回答の書き方しだいで、
  正解とそれ以外がほとんど並ぶ書き方もある(その例も一緒に描く)。

注意: 埋め込みは tests/conftest.py と同じ「文字 2 文字組」の簡易版です。
実際の埋め込みモデル(OpenAI / nomic-embed-text)の数値ではありません。仕組みを見るための図です。
仮回答は LLM が作った体で、ここでは固定の文を使っています。何度実行しても同じ数値になります。
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from rag.common import get_sample_chunks, get_sample_documents  # noqa: E402
from tests.conftest import BigramEmbeddings  # noqa: E402

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "sans-serif"]

QUESTION = "あの端末は水に強い？"
# 正解の文書にある語(IP67・3000mAh など)を言い当てた、HyDE に有利な仮回答
HYPOTHETICAL = "この製品はIP67の防水性能を持ち、水に強い設計です。バッテリーは3000mAhです。"
# 意味は合っているが、文書と語があまり重ならない仮回答
HYPOTHETICAL_VAGUE = "この製品は水に濡れても大丈夫な設計です。"


def cosine(a, b):
    a, b = np.array(a), np.array(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    emb = BigramEmbeddings()
    docs = get_sample_documents()
    labels = [d.metadata["category"] for d in docs]
    chunks = [c.page_content for c in get_sample_chunks()]
    # チャンクを、元の文書ごとにまとめる(チャンクの本文は、元の文書の一部がそのまま入っている)
    vectors = [emb.embed_documents([c for c in chunks if c in d.page_content]) for d in docs]

    def best(query):
        return [max(cosine(query, v) for v in group) for group in vectors]

    q = emb.embed_query(QUESTION)
    h = emb.embed_query(HYPOTHETICAL)
    g = emb.embed_query(HYPOTHETICAL_VAGUE)
    sq = best(q)
    sg = best(g)
    sh = best(h)

    x = np.arange(len(docs))
    fig, ax = plt.subplots(figsize=(10, 4))
    series = [
        (sq, f"質問そのもの: 「{QUESTION}」", "#90a4ae"),
        (sg, "仮回答(語があまり重ならない例)", "#f9a825"),
        (sh, "仮回答(文書の語を言い当てた例)", "#1e88e5"),
    ]
    for offset, (values, label, color) in zip((-0.27, 0, 0.27), series):
        bars = ax.bar(x + offset, values, 0.27, label=label, color=color)
        ax.bar_label(bars, fmt="%.2f", fontsize=7)  # 0 の棒は見えないので数値も書く
    ax.set_xticks(x, [f"{l}\n" + docs[i].page_content[:8] + "…" for i, l in enumerate(labels)])
    ax.set_ylabel("コサイン類似度")
    ax.set_title("HyDE の効果(簡易埋め込みでの例): 正解の文書は product")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = ROOT / "docs" / "img" / "hyde_effect.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(out)
    print("質問:", [round(s, 3) for s in sq])
    print("仮回答(語があまり重ならない):", [round(s, 3) for s in sg])
    print("仮回答(語を言い当てた):", [round(s, 3) for s in sh])
    for name, values in (("質問", sq), ("重ならない仮回答", sg), ("言い当てた仮回答", sh)):
        print(f"1位 {name}:", labels[int(np.argmax(values))] if max(values) > 0 else "なし(すべて 0)")


if __name__ == "__main__":
    main()
