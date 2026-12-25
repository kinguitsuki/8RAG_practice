"""
5. Graph RAG
==============

【概要】
    情報を「ノード（実体）」と「エッジ（関係）」から成るグラフ構造として
    表現し、質問に関連する関係性をたどって回答の根拠にするアーキテクチャです。
    ベクトル検索が「意味の近さ」で探すのに対し、Graph RAGは
    「実体同士のつながり」を明示的に扱えるのが特徴です。

【処理の流れ】
    1. あらかじめ (実体A) -[関係]-> (実体B) の形でグラフを構築しておく
    2. 質問に登場する実体（ノード）を起点に、関連するエッジをたどって事実を集める
    3. 集めた事実（トリプル）をコンテキストとしてLLMに回答させる

【向いている用途】
    脅威インテリジェンス分析（攻撃者→手法→脆弱性のようなつながりを追う）、
    組織図・製品構成など「関係性」が主役になるドメイン。
"""

import re
import unicodedata

import networkx as nx

from rag.common import CONTEXT_RULE, get_llm, wrap_context


def _normalize(text: str) -> str:
    """全角/半角と大文字/小文字の違いをそろえる(「製品Ａ」と「製品A」を同じに扱う)。"""
    return unicodedata.normalize("NFKC", text).casefold()


def _mentions(entity: str, question: str) -> bool:
    """
    質問に entity が「1つの語として」出てくるかを判定する。

    単純な `entity in question` だと「製品ABC」が「製品A」に当たってしまう。
    そこで、英数字で終わる(始まる)名前の直後(直前)に英数字や「-2」のような枝番が
    続く場合は、別の名前とみなして除外する。日本語には単語の区切りが無いので、
    「バッテリー容量」のように日本語が続く場合は一致とみなす。
    """
    name = _normalize(entity)
    before = r"(?<![a-z0-9])(?<![a-z0-9][-_])" if re.match(r"[a-z0-9]", name) else ""
    after = r"(?![-_]?[a-z0-9])" if re.search(r"[a-z0-9]$", name) else ""
    return re.search(before + re.escape(name) + after, _normalize(question)) is not None


class GraphRAG:
    """
    知識をグラフ構造で保持し、関係性をたどって回答するRAGです。
    """

    def __init__(self) -> None:
        self.llm = get_llm()

        # MultiDiGraph: 同じノード間に複数の関係（エッジ）を持てる有向グラフ。
        # 例えば「製品A」は「特性」にも「バッテリー」にも別々の関係で繋がる。
        self.graph = nx.MultiDiGraph()
        self._build_graph()

    def _build_graph(self) -> None:
        """
        デモ用の知識グラフを構築します。
        実運用ではDB(Neo4jなど)や既存の構造化データから自動生成します。
        """
        self.graph.add_edge("製品A", "防水性能", relation="IP67防水")
        self.graph.add_edge("製品A", "バッテリー", relation="3000mAh")
        self.graph.add_edge("製品A", "配送方法", relation="国内送料500円")

    def _retrieve_facts(self, entity: str) -> str:
        """
        指定したエンティティ（ノード）に関連するエッジ（関係）を
        「A-関係->B」という文字列の形にして取り出します。

        出辺（entityが起点のエッジ）だけでなく入辺（entityが終点のエッジ）も
        対象にする。例えば質問文に「製品A」が含まれず「バッテリー」のみが
        含まれる場合でも、"製品A-3000mAh->バッテリー" という入辺を
        取りこぼさずに拾えるようにするため。

        本来はNER(固有表現抽出)で質問文からエンティティを抽出しますが、
        ここでは簡略化のため、質問にノード名が語として含まれるかで判定しています(_mentions)。
        """
        if entity not in self.graph:
            return ""
        edges = list(self.graph.in_edges(entity, data=True)) + list(
            self.graph.out_edges(entity, data=True)
        )
        facts = [f"{u}-{data['relation']}->{v}" for u, v, data in edges]
        return "\n".join(facts)

    def search_facts(self, question: str) -> str:
        """
        質問文中に含まれるノードを探し、それを起点に関係を取得する。HybridRAG からも使う。
        （簡易実装。実運用ではLLMやNERライブラリでエンティティ抽出するのが望ましい）

        「製品A」と「バッテリー」の両方が質問に出ると、同じエッジが出辺と入辺の両方で
        見つかるため、順序を保ったまま重複を除く。
        """
        facts: dict[str, None] = {}
        for node in self.graph.nodes:
            if _mentions(node, question):
                facts.update(dict.fromkeys(self._retrieve_facts(node).splitlines()))
        return "\n".join(facts) or "関連情報なし"

    def run(self, question: str) -> str:
        facts = self.search_facts(question)

        prompt = (
            "以下はナレッジグラフから抽出した関係情報です。これをもとに質問に日本語で回答してください。\n"
            f"{CONTEXT_RULE}\n\n"
            f"関係情報:\n{wrap_context(facts)}\n\n"
            f"質問: {question}"
        )
        return self.llm.invoke(prompt).content


if __name__ == "__main__":
    rag = GraphRAG()
    print(rag.run("製品Aの特性について教えて"))
