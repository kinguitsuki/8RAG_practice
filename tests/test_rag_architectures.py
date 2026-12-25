"""8 種類の RAG が「どの文書を根拠として拾うか」を確かめるテスト。
LLM は偽物(受け取ったプロンプトをそのまま返す)なので、回答文字列 = LLM に渡った根拠。"""
from rag.adaptive_rag import AdaptiveRAG
from rag.common import build_vectorstore, get_sample_chunks
from rag.corrective_rag import AnswerGrade, CorrectiveRAG
from rag.graph_rag import GraphRAG
from rag.hybrid_rag import HybridRAG
from rag.hyde_rag import HyDERAG
from rag.multimodal_rag import MultimodalRAG
from rag.naive_rag import NaiveRAG


def test_sample_chunks_are_not_empty():
    chunks = get_sample_chunks()
    assert len(chunks) >= 4
    assert all(c.page_content.strip() for c in chunks)


def test_build_vectorstore_falls_back_and_searches(make_rag):
    from tests.conftest import BigramEmbeddings

    store = build_vectorstore(get_sample_chunks(), BigramEmbeddings())
    top = store.similarity_search("防水 バッテリー 製品A", k=1)[0]
    assert "製品A" in top.page_content


def test_naive_rag_retrieves_relevant_document(make_rag):
    rag = make_rag(NaiveRAG)
    answer = rag.run("返品は何日以内に返金できますか")
    assert "30日以内" in answer          # 返品ポリシーの文書が根拠に入っている


def test_hyde_searches_with_the_hypothetical_answer(make_rag):
    # 質問には文書と共通する語が無い。LLM が作る「仮の回答」の語で検索できるかを見る。
    seen = {}

    def responder(prompt: str) -> str:
        if "模範解答" in prompt:
            return "製品AはIP67の防水性能を持ちバッテリー容量は3000mAhです"
        seen["answer_prompt"] = prompt
        return prompt

    rag = make_rag(HyDERAG, responder=responder)
    rag.run("あの端末は水に強い？")
    assert "IP67" in seen["answer_prompt"]


def test_graph_rag_follows_edges_both_directions(make_rag):
    rag = make_rag(GraphRAG)
    # 起点(製品A)からの出辺
    assert "製品A-3000mAh->バッテリー" in rag.run("製品Aについて")
    # 終点(バッテリー)からの入辺も拾う(コミット履歴にある修正点の回帰テスト)
    assert "製品A-3000mAh->バッテリー" in rag.run("バッテリーについて")
    # 該当ノードが無ければ「関連情報なし」
    assert "関連情報なし" in rag.run("まったく無関係な質問")


def test_hybrid_rag_uses_both_vector_and_graph(make_rag):
    rag = make_rag(HybridRAG)
    answer = rag.run("製品Aの仕様を教えて")
    assert "IP67" in answer              # ベクトル検索由来
    assert "->" in answer                # グラフ検索由来(A-関係->B 形式)


def test_multimodal_includes_image_caption(make_rag):
    rag = make_rag(MultimodalRAG)
    answer = rag.run("USB-Cポートはどこにありますか？")
    assert "USB-C" in answer


def test_adaptive_routes_by_difficulty(make_rag):
    calls = []

    def responder(prompt: str) -> str:
        if "難易度を分類" in prompt:
            return "簡単" if "挨拶" in prompt else ("複雑" if "比較" in prompt else "通常")
        if "分解" in prompt:
            return "返品条件\n海外発送条件"
        calls.append(prompt)
        return prompt

    rag = make_rag(AdaptiveRAG, responder=responder)

    easy = rag.run("挨拶してください")
    assert "コンテキスト" not in easy            # 検索せず即答

    normal = rag.run("送料はいくらですか？")
    assert "500円" in normal

    complex_ = rag.run("返品と海外発送を比較して")
    assert "30日以内" in complex_ and "関税" in complex_   # 分解した 2 つの質問の両方を検索


def test_corrective_adds_search_only_when_insufficient(make_rag):
    sufficient = make_rag(
        CorrectiveRAG, structured=lambda _: AnswerGrade(judgment="十分")
    )
    first = sufficient.run("送料はいくらですか？")

    insufficient = make_rag(
        CorrectiveRAG, structured=lambda _: AnswerGrade(judgment="不足")
    )
    second = insufficient.run("送料はいくらですか？")

    assert len(second) > len(first)              # 「不足」なら追加検索で根拠が増える


def test_corrective_falls_back_to_extra_search_on_grading_error(make_rag):
    def boom(_):
        raise RuntimeError("grading failed")

    rag = make_rag(CorrectiveRAG, structured=boom)
    base = make_rag(CorrectiveRAG, structured=lambda _: AnswerGrade(judgment="十分")).run("送料は")
    assert len(rag.run("送料は")) > len(base)    # 失敗時は安全側(追加検索)に倒れる
