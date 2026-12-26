"""8 種類の RAG の「挙動」を、偽 LLM・偽埋め込みで測るスクリプト(API キー・ネットワーク不要)。

出力: docs/data/rag_measurements.json
  図(scripts/plot_implementation.py)と docs/implementation_summary.md の数値の元データ。

測るもの:
  scenarios      … 手法・分岐ごとの「LLM 呼び出し回数・検索回数・最後のプロンプトに入った根拠」
  top_k          … k を変えたとき、正解の文書が検索結果に入る質問の数と、渡る文字数
  chunking       … chunk_size / chunk_overlap を変えたときのチャンク数と、答えの語が残るか
  min_score      … 類似度の下限を変えたとき、正解が残る質問の数と、渡る無関係な文書の数
  hyde           … 仮回答の書き方を変えたときの、正解と正解以外の類似度
  recursion_limit… Agentic RAG の上限を変えたとき、何回で止まるか
  metric         … 同じ埋め込みで、コサイン類似度と L2 距離の上位 3 件が一致するか

注意: LLM は決まった文を返す偽物、埋め込みは tests/conftest.py の「文字 2 文字組」です。
分岐の動きと配線を見るための値で、回答や検索の品質を評価したものではありません。
検索はコサイン類似度のインメモリ実装に固定します(FAISS の有無で結果が変わらないように)。
"""
import contextlib
import json
import statistics
import sys
from pathlib import Path
from unittest import mock

import numpy as np
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.errors import GraphRecursionError

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from rag import (  # noqa: E402
    adaptive_rag,
    agentic_rag,
    corrective_rag,
    graph_rag,
    hybrid_rag,
    hyde_rag,
    multimodal_rag,
    naive_rag,
)
from rag.common import get_sample_chunks, get_sample_documents, search  # noqa: E402
from tests.conftest import CORPUS, BigramEmbeddings, corpus_documents  # noqa: E402

OUT = ROOT / "docs" / "data" / "rag_measurements.json"
MODULES = (
    naive_rag, multimodal_rag, hyde_rag, corrective_rag,
    graph_rag, hybrid_rag, adaptive_rag, agentic_rag,
)

# main.py と同じ質問。論点が 2 つ(海外発送・製品A)ある。
QUESTION = "海外発送の条件と製品Aの仕様を教えて"
GREETING = "こんにちは"  # Adaptive の「簡単」は、社内の語を含む質問では選ばれないため
CAPTION = "製品Aの背面図の説明: USB-Cポートは本体下部中央に配置されている。"
WEB_TEXT = "(偽の Web 検索結果)国際配送の相場は2000円です。"

# 偽 LLM が返す固定の文(LLM が作ったものではない)
FAKE_HYPOTHETICAL = "海外発送は一部の国に対応し、関税は購入者負担です。製品Aは防水で、バッテリーは3000mAhです。"
FAKE_REWRITE = "海外発送できる地域と送料、製品Aの重さや色などの仕様を知りたい"
FAKE_SUB_QUESTIONS = "海外発送はどの地域に対応していますか\n製品Aの防水性能とバッテリー容量は"

# top_k・チャンクの実験に使う質問 → (正解の文書, 答えの語)。文書 1 件につき 1 問。
LABELED = {
    "返品は何日以内に返金できますか": ("returns", "30日以内"),
    "海外発送の関税は誰が負担しますか": ("overseas", "購入者負担"),
    "製品Aのバッテリー容量は": ("product_a", "3000mAh"),
    "いくら以上の購入で送料が無料になりますか": ("postage", "10000円以上"),
    "保証期間は何年間ですか": ("warranty", "1年間"),
    "支払いにクレジットカードは使えますか": ("payment", "クレジットカード"),
    "100円で何ポイントたまりますか": ("points", "1点たまり"),
    "サポート窓口は何時まで営業していますか": ("support", "18時まで"),
    "製品Bの重さと色は": ("product_b", "120g"),
    "ギフト包装の料金はいくらですか": ("gift", "300円"),
    "ログインのパスワードを忘れました": ("account", "再設定メール"),
    "実店舗はどこにありますか": ("store", "東京と大阪"),
}

# 同じ 12 件を、文書とは違う言葉で聞いた質問 → 正解の文書
PARAPHRASED = {
    "買った物を送り返したらお金は戻りますか": "returns",
    "外国へ送るときの税金は誰が払いますか": "overseas",
    "あの端末は水に強いですか": "product_a",
    "配達の費用をただにするにはどうすればいいですか": "postage",
    "壊れたら無料で直してもらえますか": "warranty",
    "カードで払えますか": "payment",
    "買い物をすると何かたまりますか": "points",
    "電話で相談できる時間を知りたい": "support",
    "軽いほうの製品はどれですか": "product_b",
    "プレゼント用に包んでもらえますか": "gift",
    "暗証番号を思い出せません": "account",
    "直接見て買える場所はありますか": "store",
}

# HyDE: 上から順に、正解の文書(product)の語を多く含む。1・2・5 番目は
# scripts/plot_retrieval.py(README の表)と同じ文。
HYDE_QUERIES = [
    ("question", "あの端末は水に強い？"),
    ("vague", "この製品は水に濡れても大丈夫な設計です。"),
    ("one_word", "この製品は防水性能を持ち、水に強い設計です。"),
    ("two_words", "この製品はIP67の防水性能を持ち、水に強い設計です。"),
    ("specific", "この製品はIP67の防水性能を持ち、水に強い設計です。バッテリーは3000mAhです。"),
]


class Trace:
    """RAG の実行中に起きたこと(LLM 呼び出しと検索)を、起きた順に記録する。"""

    def __init__(self, texts=None):
        self.texts = CORPUS if texts is None else texts  # {id: 本文}。根拠に入ったかを調べる対象
        self.events = []
        self.answer_prompt = ""
        self.unrelated = 0  # 類似度 0(質問と無関係)なのに、k 件をそろえるために拾った数

    def llm(self, role, prompt):
        self.events.append(f"llm:{role}")
        if role == "answer":  # 書き換えや採点ではなく、回答を作った最後のプロンプトを残す
            self.answer_prompt = prompt

    def search(self, kind):
        self.events.append(f"search:{kind}")

    def summary(self):
        kinds = [e.split(":")[0] for e in self.events]
        return {
            "llm_calls": kinds.count("llm"),
            "searches": kinds.count("search"),
            "steps": len(self.events),
            "events": self.events,
            "evidence": evidence(self.answer_prompt, self.texts),
            "zero_similarity_hits": self.unrelated,
            "prompt_chars": len(self.answer_prompt),
        }


def evidence(prompt, texts):
    """回答を作るプロンプトに、どの根拠が入っているか。"""
    ids = [key for key, text in texts.items() if text in prompt]
    if CAPTION in prompt:
        ids.append("caption")
    ids += [f"graph:{name}" for name in ("防水性能", "バッテリー", "配送方法") if f"->{name}" in prompt]
    if WEB_TEXT in prompt:
        ids.append("web")
    return ids


class ScriptedChat(BaseChatModel):
    """プロンプトの種類を見分けて、決めておいた文を返す偽 LLM。tool_calls があればそれを順に呼ぶ。"""

    trace: object
    level: str = "通常"
    judgment: str = "十分"
    sub_questions: str = FAKE_SUB_QUESTIONS
    tool_calls: list = []
    forever: bool = False

    @property
    def _llm_type(self):
        return "scripted-fake"

    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema, **kwargs):
        def grade(prompt_value):
            self.trace.llm("grade", prompt_value.to_string())
            if self.judgment == "例外":
                raise RuntimeError("採点の失敗を再現")
            return schema(judgment=self.judgment)

        return RunnableLambda(grade)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        prompt = "\n".join(str(m.content) for m in messages)
        for marker, role, text in (
            ("模範解答", "hypothesize", FAKE_HYPOTHETICAL),
            ("難易度を分類", "classify", self.level),
            ("小さな質問に分解", "decompose", self.sub_questions),
            ("別の検索文に書き換えて", "rewrite", FAKE_REWRITE),
        ):
            if marker in prompt:
                self.trace.llm(role, prompt)
                return self._reply(AIMessage(content=text))

        done = sum(m.type == "tool" for m in messages)
        if self.forever or done < len(self.tool_calls):
            self.trace.llm("choose_tool", prompt)
            name, query = self.tool_calls[0 if self.forever else done]
            call = {"name": name, "args": {"query": query}, "id": f"call-{done}"}
            return self._reply(AIMessage(content="", tool_calls=[call]))
        self.trace.llm("answer", prompt)
        return self._reply(AIMessage(content="(偽LLMの回答)"))

    @staticmethod
    def _reply(message):
        return ChatResult(generations=[ChatGeneration(message=message)])


class TracedStore(InMemoryVectorStore):
    """検索のたびに記録し、同点の文書は登録順に並べるストア。

    この埋め込みでは、質問と共通の文字の並びが無い文書がすべて類似度 0 で同点になる。
    元の実装の並べ替えは同点の順序を保証しないので、環境で結果が変わらないようにそろえる。"""

    trace = None

    def similarity_search_with_score_by_vector(self, embedding, k=4, filter=None, **kwargs):  # noqa: A002
        everything = super().similarity_search_with_score_by_vector(
            embedding, len(self.store), filter, **kwargs
        )
        position = {doc_id: i for i, doc_id in enumerate(self.store)}
        everything.sort(key=lambda hit: (-round(hit[1], 9), position[hit[0].id]))
        hits = everything[:k]
        if self.trace:
            self.trace.search("vector")
            self.trace.unrelated += sum(score < 1e-9 for _, score in hits)
        return hits


@contextlib.contextmanager
def fakes(trace, llm, chunks=corpus_documents):
    """rag.* の LLM・埋め込み・文書・ストア・Web 検索を偽物に差し替える(抜けると元に戻る)。"""

    def build(documents, embeddings):
        store = TracedStore.from_documents(documents, embeddings)
        store.trace = trace
        return store

    class FakeWeb:
        def invoke(self, query):
            trace.search("web")
            return WEB_TEXT

    real_search = graph_rag.GraphRAG.search_facts

    def search_facts(self, question):
        trace.search("graph")
        return real_search(self, question)

    values = {
        "get_llm": lambda *a, **k: llm,
        "get_embeddings": lambda *a, **k: BigramEmbeddings(),
        "get_sample_chunks": chunks,
        "build_vectorstore": build,
    }
    with contextlib.ExitStack() as stack:
        for module in MODULES:
            for name, value in values.items():
                if hasattr(module, name):
                    stack.enter_context(mock.patch.object(module, name, value))
        stack.enter_context(mock.patch.object(agentic_rag, "DuckDuckGoSearchRun", FakeWeb))
        stack.enter_context(mock.patch.object(graph_rag.GraphRAG, "search_facts", search_facts))
        # 「採点の失敗」の場面でログにトレースバックが出るのを抑える
        stack.enter_context(mock.patch.object(corrective_rag.logger, "exception"))
        yield


def run(cls, question=QUESTION, rag_kwargs=None, chunks=corpus_documents, texts=None, **llm_kwargs):
    trace = Trace(texts)
    llm = ScriptedChat(trace=trace, **llm_kwargs)
    with fakes(trace, llm, chunks):
        rag = cls(**(rag_kwargs or {}))
        options = {"verbose": False} if cls is agentic_rag.AgenticRAG else {}
        answer = rag.run(question, **options)
    return {"question": question, **trace.summary(), "note_added": "追加の資料は見つかりません" in answer}


INTERNAL = ("search_internal_docs", "海外発送の条件")
WEB = ("web_search", "国際配送の相場")


def measure_scenarios():
    corrective, adaptive, agentic = (
        corrective_rag.CorrectiveRAG, adaptive_rag.AdaptiveRAG, agentic_rag.AgenticRAG,
    )
    return {
        "naive": run(naive_rag.NaiveRAG),
        "multimodal": run(multimodal_rag.MultimodalRAG),
        "hyde": run(hyde_rag.HyDERAG),
        "corrective_ok": run(corrective, judgment="十分"),
        "corrective_ng": run(corrective, judgment="不足"),
        "corrective_error": run(corrective, judgment="例外"),
        "corrective_no_new": run(corrective, judgment="不足", rag_kwargs={"k": len(CORPUS)}),
        "graph": run(graph_rag.GraphRAG),
        "hybrid": run(hybrid_rag.HybridRAG),
        "adaptive_easy": run(adaptive, question=GREETING, level="簡単"),
        "adaptive_guard": run(adaptive, level="簡単"),
        "adaptive_normal": run(adaptive, level="通常"),
        "adaptive_complex": run(adaptive, level="複雑"),
        "adaptive_no_split": run(adaptive, level="複雑", sub_questions=""),
        "agentic_none": run(agentic),
        "agentic_one": run(agentic, tool_calls=[INTERNAL]),
        "agentic_two": run(agentic, tool_calls=[INTERNAL, WEB]),
    }


def measure_sample_data():
    """main.py が実際に使うサンプル文書が何チャンクに分かれ、既定の k がどれだけの割合を拾うか。"""
    lengths = [len(d.page_content) for d in get_sample_documents()]
    texts = {f"chunk{i}": c.page_content for i, c in enumerate(get_sample_chunks())}
    total = len(texts)
    options = {"chunks": get_sample_chunks, "texts": texts}
    naive = run(naive_rag.NaiveRAG, **options)
    multimodal = run(multimodal_rag.MultimodalRAG, **options)
    corrective = run(corrective_rag.CorrectiveRAG, judgment="不足", **options)
    return {
        "documents": len(lengths),
        "shortest_document_chars": min(lengths),
        "longest_document_chars": max(lengths),
        "chunks": total,
        "naive_retrieved": len(naive["evidence"]),
        "multimodal_total": total + 1,
        "multimodal_retrieved": len(multimodal["evidence"]),
        "corrective_after_extra_search": len(corrective["evidence"]),
    }


def measure_top_k():
    store = TracedStore.from_documents(corpus_documents(), BigramEmbeddings())
    chars = {}

    def gold_ranks(questions):
        ranks = {}
        for question, gold in questions.items():
            hits = store.similarity_search_with_score(question, k=len(CORPUS))
            # 同点は「正解に不利な順」に数える。順位がたまたま良く見えるのを防ぐため
            score = next(s for d, s in hits if d.metadata["id"] == gold)
            ranks[question] = sum(s >= score - 1e-9 for d, s in hits if d.metadata["id"] != gold) + 1
        return ranks

    same_words = gold_ranks({q: gold for q, (gold, _) in LABELED.items()})
    paraphrased = gold_ranks(PARAPHRASED)
    for k in range(1, 7):
        # 文字数は、2 論点の質問(QUESTION)で実際に渡る文書の合計
        chars[k] = sum(len(d.page_content) for d in store.similarity_search(QUESTION, k=k))
    ranking = store.similarity_search_with_score(QUESTION, k=6)
    return {
        "questions": len(LABELED),
        "gold_rank": same_words,
        "gold_rank_paraphrased": paraphrased,
        "hits_at_k": {str(k): sum(r <= k for r in same_words.values()) for k in chars},
        "hits_at_k_paraphrased": {str(k): sum(r <= k for r in paraphrased.values()) for k in chars},
        "context_chars": {str(k): v for k, v in chars.items()},
        "two_topic_ranking": [[d.metadata["id"], round(s, 3)] for d, s in ranking],
    }


def measure_chunking(k=3):
    """12 件の文書を改行でつないだ 1 つの長い文書を、設定を変えて分割する。
    「答えの語が、検索した k 件のどれかに途切れず入っている」質問の数を数える。"""
    manual = "\n".join(CORPUS.values())

    # 分割と検索を 13 通り繰り返すので、出てくる 2 文字組だけを添字にして速くする。
    # ハッシュを使わないので、別々の 2 文字組が同じ添字に重なることもない。
    texts = [manual, *LABELED]
    index = {pair: i for i, pair in enumerate(sorted({t[i : i + 2] for t in texts for i in range(len(t) - 1)}))}

    class CompactEmbeddings(BigramEmbeddings):
        def counts(self, text):
            v = [0.0] * len(index)
            for i in range(len(text) - 1):
                v[index[text[i : i + 2]]] += 1.0
            return v

    def one(size, overlap):
        splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
        chunks = splitter.split_text(manual)
        store = TracedStore.from_texts(chunks, CompactEmbeddings())
        intact = found = 0
        used = []
        for question, (_, answer) in LABELED.items():
            hits = [d.page_content for d in store.similarity_search(question, k=k)]
            intact += any(answer in c for c in chunks)
            found += any(answer in h for h in hits)
            used.append(sum(map(len, hits)))
        return {
            "chunk_size": size, "chunk_overlap": overlap, "chunks": len(chunks),
            "answers_intact": intact, "answers_retrieved": found,
            "mean_context_chars": round(statistics.mean(used), 1),
        }

    return {
        "k": k,
        "manual_chars": len(manual),
        "questions": len(LABELED),
        "size_sweep": [one(s, s // 10) for s in (10, 15, 20, 30, 40, 80, 150, 300)],
        "overlap_sweep": [one(15, o) for o in (0, 3, 6, 9, 12)],
    }


def measure_min_score(k=3):
    """類似度の下限(min_score)を変えて、文書 12 件・質問 12 問ずつで数える。
    kept は「正解の文書が渡った質問」の数、unrelated は「1 問あたりに渡った正解以外の文書」の平均。"""
    embeddings = BigramEmbeddings()
    store = TracedStore.from_documents(corpus_documents(), embeddings)
    groups = {"same_words": {q: gold for q, (gold, _) in LABELED.items()}, "paraphrased": PARAPHRASED}
    rows = []
    for min_score in (None, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4):
        row = {"min_score": min_score}
        for name, questions in groups.items():
            results = [
                (gold, [d.metadata["id"] for d in search(store, embeddings, q, k, min_score)])
                for q, gold in questions.items()
            ]
            row[name] = {
                "kept": sum(gold in ids for gold, ids in results),
                "unrelated": round(statistics.mean(len(set(ids) - {gold}) for gold, ids in results), 2),
                "empty": sum(not ids for _, ids in results),
            }
        rows.append(row)
    return {"k": k, "questions": len(LABELED), "sweep": rows}


def cosine(a, b):
    a, b = np.array(a), np.array(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def measure_hyde():
    """サンプル文書のチャンクでの、正解(product)と、正解以外で最も高いものの類似度。"""
    embeddings, docs, rows = BigramEmbeddings(), get_sample_chunks(), []
    vectors = embeddings.embed_documents([d.page_content for d in docs])
    for key, text in HYDE_QUERIES:
        query = embeddings.embed_query(text)
        scores = [(d.metadata["category"], cosine(query, v)) for d, v in zip(docs, vectors)]
        gold = max(s for name, s in scores if name == "product")
        name, other = max((x for x in scores if x[0] != "product"), key=lambda x: x[1])
        winner = "none" if max(gold, other) == 0 else ("product" if gold > other else name)
        rows.append({"key": key, "text": text, "gold": round(gold, 3), "best_other": round(other, 3), "top": winner})
    return rows


def measure_recursion_limit():
    """ツールを呼び続ける偽 LLM が何回で止まるかと、完走できるツール往復の最大数。"""
    rows = []
    for limit in (2, 4, 6, 8, 10, 15, 20, 25):
        with mock.patch.object(agentic_rag.AgenticRAG, "RECURSION_LIMIT", limit):
            trace = Trace()
            llm = ScriptedChat(trace=trace, tool_calls=[INTERNAL], forever=True)
            with fakes(trace, llm):
                try:
                    agentic_rag.AgenticRAG().run(QUESTION, verbose=False)
                    raise AssertionError("止まるはずの LLM が完走した")
                except GraphRecursionError:
                    pass
            finished = 0
            for rounds in range(1, limit + 1):
                try:
                    run(agentic_rag.AgenticRAG, tool_calls=[INTERNAL] * rounds)
                    finished = rounds
                except GraphRecursionError:
                    break
        s = trace.summary()
        rows.append({
            "limit": limit, "llm_calls_until_stop": s["llm_calls"],
            "searches_until_stop": s["searches"], "max_tool_rounds_that_finish": finished,
        })
    return rows


def measure_metric(k=3):
    """FAISS は LangChain の既定で L2 距離、インメモリ実装はコサイン類似度で並べる。
    長さをそろえていないベクトルだと結果がどれだけ食い違うかを、numpy で計算する
    (FAISS 自体は動かしていない)。"""
    embeddings = BigramEmbeddings()
    vectors = np.array([embeddings.counts(text) for text in CORPUS.values()])
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    raw_same = unit_same = compared = 0
    for question in LABELED:
        q = np.array(embeddings.counts(question))
        nq = q / np.linalg.norm(q)
        by_cosine = np.sort(-(unit @ nq))
        by_l2 = np.sort(np.linalg.norm(vectors - q, axis=1))
        if by_cosine[k] - by_cosine[k - 1] < 1e-9 or by_l2[k] - by_l2[k - 1] < 1e-9:
            continue  # 同点で上位 k 件が決まらない質問は比べない
        compared += 1
        top = lambda values: set(np.argsort(values)[:k].tolist())  # noqa: E731
        reference = top(-(unit @ nq))
        raw_same += reference == top(np.linalg.norm(vectors - q, axis=1))
        unit_same += reference == top(np.linalg.norm(unit - nq, axis=1))
    return {"k": k, "compared": compared, "same_raw": raw_same, "same_normalized": unit_same}


def measure():
    return {
        "note": "決定的な偽埋め込み・偽LLMによる挙動の記録。実品質の評価ではない。"
        " / Behaviour under deterministic fake embeddings and a fake LLM; not a quality evaluation.",
        "corpus_size": len(CORPUS),
        "scenarios": measure_scenarios(),
        "sample_data": measure_sample_data(),
        "top_k": measure_top_k(),
        "chunking": measure_chunking(),
        "min_score": measure_min_score(),
        "hyde": measure_hyde(),
        "recursion_limit": measure_recursion_limit(),
        "metric": measure_metric(),
    }


def main():
    result = measure()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(OUT)
    for name, s in result["scenarios"].items():
        print(f"{name:18} LLM {s['llm_calls']} 検索 {s['searches']} 根拠 {s['evidence']} {s['events']}")
    for key in ("sample_data", "top_k", "min_score", "hyde", "recursion_limit", "metric", "chunking"):
        print(key, json.dumps(result[key], ensure_ascii=False))


if __name__ == "__main__":
    main()
