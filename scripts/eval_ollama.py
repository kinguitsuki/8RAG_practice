"""実際の Ollama(LLM と埋め込み)で、RAG の方式ごとに「検索の当たり」と「回答の正誤」を測るスクリプト。

使い方(Ollama が起動していて、LLM と埋め込みモデルを pull 済みであること):
    LLM_PROVIDER=ollama OLLAMA_MODEL=<チャットモデル> python scripts/eval_ollama.py
    出力: docs/data/rag_eval_ollama.json(質問ごとの回答・取得した根拠・判定を含む)

測るもの(方式ごと):
  検索ヒット率 … 答えを含む 1 文(gold_snippet)が、最後に LLM へ渡した根拠に入った質問の割合
  回答の正答率 … 回答に、正解の語がそろって入っているか(自動判定。語の一致なので、言い回しの違いは誤判定になりうる)
質問は 24 問(サンプル文書 6 件 × 4 問)。LLM は temperature=0 ですが、同じ結果になる保証はありません。

測っていない方式: Graph / Hybrid(固定の小さなグラフ「製品A」用で、この FAQ には使えない)、
Multimodal(画像キャプション用)、Agentic(ツール呼び出し対応のモデルと Web 検索が必要)。
"""
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from rag import adaptive_rag, corrective_rag, hyde_rag, naive_rag  # noqa: E402
from rag import common  # noqa: E402

OUT = ROOT / "docs" / "data" / "rag_eval_ollama.json"

# (質問, 答えを含む 1 文, 回答に必要な語, "all" = すべて / "any" = どれか 1 つ)
QUESTIONS = [
    ("未開封の商品は、到着から何日以内なら返金できますか", "30日以内に返金", ["30日"], "all"),
    ("開封済みの商品が初期不良のとき、到着から何日以内に連絡すればよいですか", "到着から14日以内", ["14日"], "all"),
    ("お客様の都合で返品するとき、返送料は誰が負担しますか", "お客様のご負担", ["お客様"], "all"),
    ("返金は、検品のあと何営業日以内に行われますか", "7営業日以内", ["7営業日"], "all"),
    ("海外発送に対応している地域はどこですか", "台湾、韓国、シンガポール、アメリカ、カナダ",
     ["台湾", "韓国", "シンガポール", "アメリカ", "カナダ"], "all"),
    ("海外発送で、関税や輸入税は誰が負担しますか", "購入者負担", ["購入者"], "all"),
    ("リチウムイオン電池を内蔵した製品は、海外へ 1 回の注文で何台まで送れますか", "1回の注文で2台まで", ["2台"], "all"),
    ("海外発送で、お届けまでの目安は何日ですか", "発送から7日から14日", ["7日", "14日"], "all"),
    ("製品Aのバッテリー容量は何mAhですか", "3000mAh", ["3000"], "all"),
    ("製品Aの本体の重さは何グラムですか", "180g", ["180"], "all"),
    ("製品Aの充電端子は何ですか", "USB-C", ["USB-C", "USB‑C", "USBタイプC", "USB Type-C"], "any"),
    ("製品Aを海水で使った場合、保証の対象になりますか", "海水、温泉、せっけん水での使用は保証の対象外",
     ["対象外", "対象になりません", "保証されません", "保証されない", "対象ではありません"], "any"),
    ("国内の送料はいくらですか", "国内一律500円", ["500円"], "all"),
    ("送料が無料になるのは、何円以上の購入のときですか", "10000円以上", ["10000円", "1万円"], "any"),
    ("平日の何時までに注文すれば、当日に発送されますか", "午後2時まで", ["午後2時", "14時"], "any"),
    ("不在で持ち戻りになった荷物の保管期間は何日間ですか", "保管期間は7日間", ["7日"], "all"),
    ("保証期間は、お買い上げ日からどのくらいですか", "1年間", ["1年"], "all"),
    ("ユーザー登録をすると、保証期間はどうなりますか", "6か月延長", ["6か月", "半年"], "any"),
    ("保証を受けるために必要な書類は何ですか", "注文確認メールか納品書", ["納品書"], "all"),
    ("修理中に、代替機を貸し出してもらえますか", "代替機の貸し出しは行っていません",
     ["行っていません", "行っていない", "貸し出していません"], "any"),
    ("サポート窓口の営業時間を教えてください", "平日9時から18時", ["9時", "18時"], "all"),
    ("問い合わせの前に用意するものは何ですか", "注文番号と製品の型番", ["注文番号", "型番"], "all"),
    ("サポート窓口が一番混み合うのはいつですか", "月曜の午前", ["月曜"], "all"),
    ("店舗でサポートを受けられますか", "店舗でのサポートは行っていません",
     ["行っていません", "行っていない", "受けられません"], "any"),
]

METHODS = [
    ("Naive", naive_rag.NaiveRAG),
    ("HyDE", hyde_rag.HyDERAG),
    ("Corrective", corrective_rag.CorrectiveRAG),
    ("Adaptive", adaptive_rag.AdaptiveRAG),
]


def is_correct(answer: str, needed: list[str], mode: str) -> bool:
    hits = [w in answer for w in needed]
    return all(hits) if mode == "all" else any(hits)


def make_recorder():
    """get_llm() の代わりに返す LLM。LLM に渡した全プロンプトを log に残す。"""
    from langchain_ollama import ChatOllama

    log: list[str] = []

    class Recorder(ChatOllama):
        def _generate(self, messages, *args, **kwargs):
            log.append("\n".join(str(m.content) for m in messages))
            return super()._generate(messages, *args, **kwargs)

    import os
    llm = Recorder(
        model=os.getenv("OLLAMA_MODEL", common.DEFAULT_OLLAMA_MODEL),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.0,
        num_predict=512,  # 終わらない出力(同じ語の繰り返しなど)で全体が止まらないように、長さに上限を付ける
        client_kwargs={"timeout": 180},
    )
    return llm, log


def main() -> None:
    assert common.get_provider() == "ollama", "LLM_PROVIDER=ollama を設定してください"
    chunks = common.get_sample_chunks()
    for q, snippet, _, _ in QUESTIONS:  # 正解の 1 文が、どれか 1 つのチャンクに収まっていることの確認
        assert any(snippet in c.page_content for c in chunks), f"チャンクに無い: {snippet}"

    llm, log = make_recorder()
    for mod in (naive_rag, hyde_rag, corrective_rag, adaptive_rag):
        mod.get_llm = lambda *a, **k: llm

    results = {}
    # 「RAG なし」(根拠を渡さず LLM だけで答える)も測り、文書が効いているかを見る
    plan = [("RAG なし", None)] + METHODS
    for name, cls in plan:
        rag = cls() if cls else None
        rows = []
        for q, snippet, needed, mode in QUESTIONS:
            log.clear()
            t0 = time.time()
            try:
                answer = llm.invoke(f"次の質問に簡潔に日本語で答えてください: {q}").content if rag is None else rag.run(q)
                error = None
            except Exception as e:  # 1 問の失敗で全体を止めない。失敗は失敗として数える
                answer, error = "", f"{type(e).__name__}: {e}"[:200]
            seconds = time.time() - t0
            prompts = [p for p in log if "<資料" in p]
            evidence = prompts[-1] if prompts else ""
            rows.append({
                "question": q, "answer": answer, "error": error, "seconds": round(seconds, 1),
                "retrieved": bool(evidence) and snippet in evidence,
                "had_evidence": bool(evidence),
                "llm_calls": len(log),
                "auto_correct": bool(answer) and is_correct(answer, needed, mode),
            })
            print(f"[{name}] {'○' if rows[-1]['auto_correct'] else '×'} 検索{'○' if rows[-1]['retrieved'] else '×'} {seconds:4.1f}s {q}", flush=True)
        results[name] = rows

    summary = {
        name: {
            "n": len(rows),
            "retrieval_hit": sum(r["retrieved"] for r in rows),
            "auto_correct": sum(r["auto_correct"] for r in rows),
            "errors": sum(bool(r["error"]) for r in rows),
            "median_seconds": statistics.median(r["seconds"] for r in rows),
            "mean_llm_calls": round(statistics.mean(r["llm_calls"] for r in rows), 2),
        }
        for name, rows in results.items()
    }
    import os
    OUT.write_text(json.dumps({
        "llm": os.getenv("OLLAMA_MODEL", common.DEFAULT_OLLAMA_MODEL),
        "embedding": os.getenv("OLLAMA_EMBEDDING_MODEL", common.DEFAULT_OLLAMA_EMBEDDING_MODEL),
        "k": 3, "chunks": len(chunks), "summary": summary, "results": results,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
