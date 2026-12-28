"""eval_ollama.py の結果(docs/data/rag_eval_ollama.json)から、方式ごとの表を作り直すスクリプト。

自動判定は、現在の eval_ollama.QUESTIONS の語で付け直す(Ollama は使わない)。
手動判定(MANUAL_CORRECT)は、全回答を人が(この記録では Claude が)読んで付けたもの。
第三者の判定ではないので、疑わしければ JSON の回答を読んで付け直してください。

判定の基準: 回答が、サンプル文書の内容と一致する答えを述べていれば正解。
  - 「情報がありません」と答えたのに、文書に答えがある質問は誤り
  - 文書にない一般論や推測が、たまたま一致した場合も正解に数える(「RAG なし」の列がそれ)
  - 結論は正しいが、根拠の引用が誤っているもの(Adaptive の 12 番)は、結論で判定した
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from scripts.eval_ollama import QUESTIONS, is_correct  # noqa: E402

DATA = ROOT / "docs" / "data" / "rag_eval_ollama.json"

# 質問の番号(1 始まり)。2026-12-28 の実行結果に対する判定。
MANUAL_CORRECT = {
    "RAG なし": [3, 6, 11, 12, 15, 16, 17],
    "Naive": [1, 2, 4, 5, 6, 7, 15, 18, 19, 21],
    "HyDE": [1, 2, 3, 4, 5, 6, 8, 9, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21, 23, 24],
    "Corrective": [1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 23, 24],
    "Adaptive": [1, 2, 4, 5, 6, 7, 8, 12, 14, 15, 17, 18, 19, 20, 21, 23, 24],
}


def main() -> None:
    d = json.loads(DATA.read_text(encoding="utf-8"))
    print(f"LLM: {d['llm']} / 埋め込み: {d['embedding']} / k = {d['k']} / チャンク {d['chunks']} 件 / 質問 {len(QUESTIONS)} 問\n")
    print("| 方式 | 検索ヒット | 回答の正解(手動判定) | 回答の正解(語の自動判定) | LLM 呼び出し(平均) | 1 問の中央値(秒) |")
    print("|---|---|---|---|---|---|")
    for name, rows in d["results"].items():
        auto = sum(
            bool(r["answer"]) and is_correct(r["answer"], q[2], q[3]) for r, q in zip(rows, QUESTIONS)
        )
        hit = f"{sum(r['retrieved'] for r in rows)} / {len(rows)}" if name != "RAG なし" else "(検索なし)"
        calls = sum(r["llm_calls"] for r in rows) / len(rows)
        secs = sorted(r["seconds"] for r in rows)
        median = (secs[len(secs) // 2 - 1] + secs[len(secs) // 2]) / 2
        print(f"| {name} | {hit} | {len(MANUAL_CORRECT[name])} / {len(rows)} | {auto} / {len(rows)} | {calls:.1f} | {median:.1f} |")


if __name__ == "__main__":
    main()
