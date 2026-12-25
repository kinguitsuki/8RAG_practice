"""検索の様子を図にするスクリプト(API キー・LLM・ネットワーク不要)。

出力: docs/img/hyde_effect.png
  「質問そのもの」と「HyDE の仮回答」を、それぞれサンプル文書 4 件とどれだけ似ているかで比べる。
  質問が短く文書と語が重ならないとき、仮回答で検索すると正しい文書に近づくことを示す。

注意: 埋め込みは tests/conftest.py と同じ「文字 2 文字組」の簡易版です。
実際の埋め込みモデル(OpenAI / nomic-embed-text)の数値ではありません。仕組みを見るための図です。
仮回答は LLM が作った体で、ここでは固定の文を使っています。
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from rag.common import get_sample_documents  # noqa: E402
from tests.conftest import BigramEmbeddings  # noqa: E402

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "sans-serif"]

QUESTION = "あの端末は水に強い？"
HYPOTHETICAL = "この製品はIP67の防水性能を持ち、水に強い設計です。バッテリーは3000mAhです。"


def cosine(a, b):
    a, b = np.array(a), np.array(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    emb = BigramEmbeddings()
    docs = get_sample_documents()
    labels = [d.metadata["category"] for d in docs]
    doc_vecs = emb.embed_documents([d.page_content for d in docs])
    q = emb.embed_query(QUESTION)
    h = emb.embed_query(HYPOTHETICAL)
    sq = [cosine(q, v) for v in doc_vecs]
    sh = [cosine(h, v) for v in doc_vecs]

    x = np.arange(len(docs))
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.bar(x - 0.2, sq, 0.4, label=f"質問そのもの: 「{QUESTION}」", color="#90a4ae")
    ax.bar(x + 0.2, sh, 0.4, label="HyDE の仮回答", color="#1e88e5")
    ax.set_xticks(x, [f"{l}\n" + docs[i].page_content[:10] + "…" for i, l in enumerate(labels)])
    ax.set_ylabel("コサイン類似度")
    ax.set_title("HyDE の効果(簡易埋め込みでの例): 正解の文書は product")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = ROOT / "docs" / "img" / "hyde_effect.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(out)
    print("質問:", [round(s, 3) for s in sq])
    print("仮回答:", [round(s, 3) for s in sh])
    print("1位 質問:", labels[int(np.argmax(sq))], "/ 仮回答:", labels[int(np.argmax(sh))])


if __name__ == "__main__":
    main()
