"""実装まとめ(docs/implementation_summary.md)の図を描くスクリプト。

入力: docs/data/rag_measurements.json(scripts/measure_rags.py の出力)と scripts/flow_spec.py
出力: docs/img/impl_*.png(日本語)と docs/img/impl_*_en.png(英語)

使い方:
    python scripts/measure_rags.py
    python scripts/plot_implementation.py      # matplotlib が必要

どの図にも「偽埋め込み・偽 LLM による挙動の可視化で、品質の評価ではない」と書き込む。
"""
import json
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from scripts.flow_spec import BRANCHES, FLOWS  # noqa: E402

DATA = ROOT / "docs" / "data" / "rag_measurements.json"
IMG = ROOT / "docs" / "img"

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, RED = "#8a8a8a", "#ec4647"
KIND = {  # 種類: (枠の色, 塗り, 日本語, 英語)
    "llm": (BLUE, "#e3effc", "LLM 呼び出し", "LLM call"),
    "search": (ORANGE, "#fdebe1", "検索", "Search"),
    "code": (AQUA, "#dcf6f0", "それ以外の処理", "Other code"),
    "end": (GRAY, "#f2f2f2", "終わり", "End"),
    "error": (RED, "#fde8e8", "例外で終わる", "Ends with an exception"),
}
NOTE = {
    "ja": "決定的な偽埋め込み(文字 2 文字組)と、決まった文を返す偽 LLM による挙動の可視化です。実品質の評価ではありません。",
    "en": "Behaviour under a deterministic fake embedding (character bigrams) and a fake LLM with fixed replies. "
          "Not an evaluation of real quality.",
}
SCENARIO = {
    "naive": ("1. Naive", "1. Naive"),
    "multimodal": ("2. Multimodal", "2. Multimodal"),
    "hyde": ("3. HyDE", "3. HyDE"),
    "corrective_ok": ("4. Corrective(採点: 十分)", "4. Corrective (graded sufficient)"),
    "corrective_ng": ("4. Corrective(採点: 不足)", "4. Corrective (graded lacking)"),
    "graph": ("5. Graph", "5. Graph"),
    "hybrid": ("6. Hybrid", "6. Hybrid"),
    "adaptive_easy": ("7. Adaptive(簡単)※", "7. Adaptive (easy)*"),
    "adaptive_normal": ("7. Adaptive(通常)", "7. Adaptive (normal)"),
    "adaptive_complex": ("7. Adaptive(複雑)", "7. Adaptive (complex)"),
    "agentic_one": ("8. Agentic(社内検索 1 回)", "8. Agentic (1 internal search)"),
    "agentic_two": ("8. Agentic(社内 + Web)", "8. Agentic (internal + web)"),
}
EVIDENCE = {
    "overseas": ("海外発送", "overseas"), "product_a": ("製品A", "product A"),
    "product_b": ("製品B", "product B"), "returns": ("返品", "returns"),
    "postage": ("送料", "postage"), "warranty": ("保証", "warranty"),
    "payment": ("支払い", "payment"), "points": ("ポイント", "points"),
    "support": ("窓口", "support"), "gift": ("ギフト", "gift"),
    "account": ("ログイン", "account"), "store": ("店舗", "store"),
    "caption": ("画像の説明", "caption"), "graph:防水性能": ("防水性能", "waterproof"),
    "graph:バッテリー": ("バッテリー", "battery"), "graph:配送方法": ("配送方法", "delivery"),
    "web": ("Web 検索", "web result"),
}
NEEDED = ("overseas", "product_a")

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # 代替フォントの警告を抑える
plt.rcParams.update({
    "font.family": ["Yu Gothic", "Meiryo", "MS Gothic", "sans-serif"], "font.weight": "medium",
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#bbbbbb",
    "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.axisbelow": True,
})


class Lang:
    """日本語と英語の文を、言語に合わせて選ぶ。"""

    def __init__(self, code):
        self.code = code

    def __call__(self, ja, en):
        return ja if self.code == "ja" else en

    def save(self, fig, name, title, bottom=0.02):
        fig.suptitle(title, x=0.01, y=0.995, ha="left", va="top", fontsize=14, fontweight="bold")
        fig.text(0.01, bottom * 0.3, NOTE[self.code], ha="left", va="bottom", fontsize=8.5, color=MUTED)
        path = IMG / f"impl_{name}{'' if self.code == 'ja' else '_en'}.png"
        fig.savefig(path, dpi=130, facecolor="white", metadata={"Software": None})
        plt.close(fig)
        print(path.relative_to(ROOT))


def box(ax, x, y, w, h, kind, label, code):
    edge, fill, *_ = KIND[kind]
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.06",
        fc=fill, ec=edge, lw=1.6, zorder=3,
    ))
    ax.text(x, y + h * 0.17, label, ha="center", va="center", fontsize=9.5, fontweight="bold", zorder=4)
    ax.text(x, y - h * 0.22, code, ha="center", va="center", fontsize=7.6, color=MUTED, zorder=4)


def arrow(ax, start, end, label="", bend=0.0, label_at=0.5, label_shift=(0, 0)):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=12, lw=1.3, color="#555555",
        shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={bend}", zorder=2,
    ))
    if label:
        x = start[0] + (end[0] - start[0]) * label_at + label_shift[0]
        y = start[1] + (end[1] - start[1]) * label_at + label_shift[1]
        ax.text(x, y, label, ha="center", va="center", fontsize=8.3, color=INK, zorder=5,
                bbox={"fc": "white", "ec": "none", "pad": 1})


def kind_legend(fig, t, kinds, y):
    handles = [Patch(fc=KIND[k][1], ec=KIND[k][0], lw=1.5, label=t(*KIND[k][2:])) for k in kinds]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.995, y), ncol=len(kinds),
               frameon=False, fontsize=9)


def counts(t, scenario):
    return t(f"LLM {scenario['llm_calls']} 回・検索 {scenario['searches']} 回",
             f"LLM {scenario['llm_calls']}, search {scenario['searches']}")


def plot_flows(data, t):
    """8 手法の処理の流れ。箱の下段は rag/ のコードにある名前。"""
    rows = [max(n[1] for n in f["nodes"]) + 1 for f in FLOWS]
    gap = 0.45
    total = sum(rows) + gap * len(FLOWS)
    fig, ax = plt.subplots(figsize=(15, total * 0.86 + 1))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.945, bottom=0.035)
    w, h, step = 1.5, 0.66, 1.95
    left = 2.35
    y_top = total
    for flow, n_rows in zip(FLOWS, rows):
        middle = y_top - (n_rows + gap) / 2
        ax.axhline(y_top, color=GRID, lw=1, zorder=0)
        ax.text(0.0, middle + 0.16, flow["title"], fontsize=13, fontweight="bold", va="center")
        lines = [counts(t, data["scenarios"][s]) for s in flow["scenario"]]
        text = lines[0]
        if len(lines) > 1:  # 分岐で回数が変わる手法は、範囲だけを示す
            llm = [data["scenarios"][s]["llm_calls"] for s in flow["scenario"]]
            search = [data["scenarios"][s]["searches"] for s in flow["scenario"]]
            span = lambda v: f"{min(v)}〜{max(v)}" if min(v) != max(v) else f"{v[0]}"  # noqa: E731
            text = t(f"LLM {span(llm)} 回・検索 {span(search)} 回",
                     f"LLM {span(llm)}, search {span(search)}".replace("〜", "–"))
        ax.text(0.0, middle - 0.2, text, fontsize=9, color=MUTED, va="center")
        at = [(left + c * step, y_top - gap / 2 - r - 0.5) for c, r, *_ in flow["nodes"]]
        for (x, y), (_, _, kind, ja, en, code) in zip(at, flow["nodes"]):
            box(ax, x, y, w, h, kind, t(ja, en), code)
        for a, b, ja, en in flow["edges"]:
            (x1, y1), (x2, y2) = at[a], at[b]
            arrow(ax, (x1 + w / 2, y1), (x2 - w / 2, y2), t(ja, en), label_at=0.5,
                  label_shift=(0, 0.17 if y1 == y2 else 0))
        y_top -= n_rows + gap
    ax.set_xlim(-0.05, left + 5 * step + w / 2 + 0.05)
    ax.set_ylim(0, total)
    ax.axis("off")
    kind_legend(fig, t, ("llm", "search", "code"), 0.998)
    t.save(fig, "flows", t("8 手法の処理の流れ(下段はコード上の名前。8 はツールを 2 回使う例)",
                           "Flow of the 8 methods (lower line = name in the code; 8 shows a two-tool run)"))


# 分岐図のラベルが重ならないようにするための、図ごとの微調整 {(図, 矢印): (曲がり, 位置, ずらし)}
TWEAK = {
    (0, 2): (0, 0.5, (-0.05, 0.08)), (0, 3): (0, 0.5, (-0.05, -0.08)),
    (0, 4): (0, 0.5, (0.02, 0.0)), (0, 5): (0, 0.5, (0, 0.13)),
    (1, 1): (0, 0.5, (-0.05, 0.05)), (1, 2): (0, 0.5, (0, 0.13)), (1, 3): (0, 0.5, (0, 0)),
    (1, 4): (0, 0.5, (0, 0.13)), (1, 5): (0, 0.5, (0, 0)), (1, 7): (0, 0.5, (0, 0.13)),
    (2, 0): (-0.12, 0.5, (-0.1, 0.33)), (2, 1): (-0.12, 0.5, (0, 0)),
    (2, 2): (-0.12, 0.5, (0.35, 0.22)), (2, 3): (-0.12, 0.5, (0, 0)),
    (2, 4): (0, 0.5, (0, 0.13)), (2, 5): (0, 0.5, (0, 0)),
}
# Agentic の往復の矢印は、行きと帰りが重ならないように始点と終点を直接決める
ROUND_TRIP = {
    (2, 0): ((0.4, 1.21), (3.19, 2.05)), (2, 1): ((3.6, 1.79), (0.71, 1.12)),
    (2, 2): ((0.71, 0.88), (3.6, 0.21)), (2, 3): ((3.19, -0.05), (0.4, 0.79)),
}


def border(center, toward, w, h):
    """center の箱の縁のうち、toward に向いた点。"""
    dx, dy = toward[0] - center[0], toward[1] - center[1]
    scale = min(w / 2 / abs(dx) if dx else 9, h / 2 / abs(dy) if dy else 9)
    return center[0] + dx * scale, center[1] + dy * scale


def plot_branches(data, t):
    """Corrective / Adaptive / Agentic の状態遷移と、経路ごとの実測回数。"""
    fig, axes = plt.subplots(3, 2, figsize=(15, 13.5), width_ratios=[4.1, 1])
    fig.subplots_adjust(left=0.01, right=0.99, top=0.915, bottom=0.04, hspace=0.16, wspace=0.03)
    w, h, step = 1.42, 0.42, 1.95
    for i, (branch, (ax, side)) in enumerate(zip(BRANCHES, axes)):
        at = [(n[0] * step, n[1]) for n in branch["nodes"]]
        for point, (_, _, kind, ja, en, code) in zip(at, branch["nodes"]):
            box(ax, *point, w, h, kind, t(ja, en), code)
        for j, (a, b, ja, en) in enumerate(branch["edges"]):
            bend, where, shift = TWEAK.get((i, j), (0, 0.5, (0, 0)))
            start, end = border(at[a], at[b], w, h), border(at[b], at[a], w, h)
            start, end = ROUND_TRIP.get((i, j), (start, end))
            arrow(ax, start, end, t(ja, en), bend, where, shift)
        ax.set_title(t(*branch["title"]), fontsize=12)
        ax.set_xlim(-w / 2 - 0.05, 5 * step + w / 2 + 0.05)
        ax.set_ylim(-0.35, 2.35)
        ax.axis("off")

        side.axis("off")
        side.set_xlim(0, 1)
        side.set_ylim(0, 1)
        side.text(0, 0.93, t("経路ごとの実測回数", "Measured per path"), fontweight="bold", fontsize=10)
        side.text(0.74, 0.84, "LLM", ha="center", color=MUTED, fontsize=9)
        side.text(0.93, 0.84, t("検索", "Search"), ha="center", color=MUTED, fontsize=9)
        for row, (ja, en, key) in enumerate(branch["runs"]):
            y = 0.74 - row * 0.115
            side.plot([0, 1], [y + 0.055] * 2, color=GRID, lw=0.8)
            side.text(0, y, t(ja, en), va="center", fontsize=9)
            side.text(0.74, y, data["scenarios"][key]["llm_calls"], ha="center", va="center", fontsize=11)
            side.text(0.93, y, data["scenarios"][key]["searches"], ha="center", va="center", fontsize=11)
    kind_legend(fig, t, ("llm", "search", "code", "end", "error"), 0.972)
    t.save(fig, "branches", t("分岐のある 3 手法の状態遷移", "State transitions of the 3 branching methods"))


def plot_calls(data, t):
    names = list(SCENARIO)
    rows = [data["scenarios"][n] for n in names]
    y = range(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(12, 6), sharey=True)
    fig.subplots_adjust(left=0.235, right=0.985, top=0.87, bottom=0.13, wspace=0.12)
    panels = (
        ("llm_calls", t("LLM 呼び出し(回)", "LLM calls"), BLUE),
        ("searches", t("検索(回)", "Searches"), ORANGE),
        ("steps", t("合計ステップ(LLM + 検索)", "Total steps (LLM + search)"), GRAY),
    )
    for ax, (key, title, color) in zip(axes, panels):
        bars = ax.barh(y, [r[key] for r in rows], height=0.6, color=color)
        ax.bar_label(bars, padding=3, fontsize=10, color=INK)
        ax.set_title(title)
        ax.set_xlim(0, max(r["steps"] for r in rows) + 0.7)  # 3 枚で棒の長さを直接比べられるように
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_yticks(y, [t(*SCENARIO[n]) for n in names])
    axes[0].invert_yaxis()
    fig.text(0.01, 0.055, t(
        "質問: 「海外発送の条件と製品Aの仕様を教えて」  ※「簡単」だけは「こんにちは」(社内の語を含む質問では選ばれないため)",
        "Question: overseas shipping terms and the specs of product A.  "
        "* \"easy\" uses \"Hello\" (never chosen for questions with internal keywords)",
    ), fontsize=9, color=INK)
    t.save(fig, "calls", t("手法ごとの LLM 呼び出しと検索の回数", "LLM calls and searches per method"), 0.05)


def plot_evidence(data, t):
    names = [n for n in SCENARIO if n != "adaptive_easy"]
    columns = list(EVIDENCE)
    fig, ax = plt.subplots(figsize=(13, 6.6))
    fig.subplots_adjust(left=0.2, right=0.95, top=0.73, bottom=0.12)
    ax.axvspan(-0.5, len(NEEDED) - 0.5, color="#e3effc", lw=0, zorder=0)
    for row, name in enumerate(names):
        found = data["scenarios"][name]["evidence"]
        for col, key in enumerate(columns):
            if key in found:
                color = BLUE if key in NEEDED else GRAY if key in list(EVIDENCE)[:12] else AQUA
                ax.scatter(col, row, s=130, color=color, zorder=3)
            else:
                ax.scatter(col, row, s=10, color="#d0d0d0", zorder=2)
    ax.set_yticks(range(len(names)), [t(*SCENARIO[n]).rstrip("※*") for n in names])
    ax.set_xticks(range(len(columns)), [t(*EVIDENCE[c]) for c in columns], rotation=40, ha="left", color=INK)
    ax.xaxis.tick_top()
    ax.set_xlim(-0.5, len(columns) - 0.5)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for x in (11.5, 12.5, 15.5):
        ax.axvline(x, color="#bbbbbb", lw=1)
    groups = ((5.5, t("文書 12 件", "12 documents")), (12, t("画像", "Image")),
              (14, t("グラフの関係", "Graph edges")), (16, "Web"))
    for x, label in groups:
        ax.text(x, len(names) - 0.35, label, ha="center", va="top", fontsize=9, color=MUTED)
    handles = [
        Line2D([], [], marker="o", ls="", ms=10, color=BLUE, label=t("質問に必要な文書", "Needed for the question")),
        Line2D([], [], marker="o", ls="", ms=10, color=GRAY, label=t("それ以外の文書", "Other documents")),
        Line2D([], [], marker="o", ls="", ms=10, color=AQUA, label=t("文書以外の根拠", "Evidence other than documents")),
        Line2D([], [], marker="o", ls="", ms=3, color="#c0c0c0", label=t("渡っていない", "Not passed")),
    ]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.99, 0.95), ncol=4, frameon=False, fontsize=9)
    t.save(fig, "evidence", t("回答を作る LLM に渡った根拠(手法ごと)",
                              "Evidence passed to the answering LLM, per method"), 0.04)


def plot_top_k(data, t):
    top = data["top_k"]
    ks = [int(k) for k in top["context_chars"]]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.9))
    fig.subplots_adjust(left=0.05, right=0.985, top=0.82, bottom=0.18, wspace=0.42)
    ax = axes[0]
    for key, label, color, dy in (
        ("hits_at_k", t("文書と同じ言葉の質問", "Same words as the document"), BLUE, -0.75),
        ("hits_at_k_paraphrased", t("言い換えた質問", "Paraphrased question"), ORANGE, 0.65),
    ):
        values = [top[key][str(k)] for k in ks]
        ax.plot(ks, values, color=color, lw=2, marker="o", ms=7)
        ax.text(ks[0], values[0] + dy, label, color=INK, fontsize=9.5, va="center")
        ax.text(ks[-1] + 0.12, values[-1], values[-1], va="center", fontsize=10)
    ax.set_title(t(f"正解が上位 k 件に入る質問(全 {top['questions']} 問)",
                   f"Questions with the right doc in top k (of {top['questions']})"))
    ax.set_ylim(0, top["questions"] + 0.8)
    ax.set_yticks(range(0, 13, 3))
    ax.grid(axis="y", color=GRID)

    ax = axes[1]
    bars = ax.bar(ks, list(top["context_chars"].values()), width=0.6, color=BLUE)
    ax.bar_label(bars, padding=2, fontsize=10)
    ax.set_title(t("LLM に渡る文書の文字数(2 論点の質問)", "Characters passed (two-topic question)"))
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    for a in axes[:2]:
        a.set_xticks(ks)
        a.set_xlabel(t("k(検索で取る件数。既定は 3、Multimodal は 4)", "k (documents retrieved; default 3, Multimodal 4)"),
                     fontsize=9)

    ax = axes[2]
    ranking = top["two_topic_ranking"]
    colors = [BLUE if name in NEEDED else GRAY for name, _ in ranking]
    bars = ax.barh(range(1, len(ranking) + 1), [s for _, s in ranking], height=0.6, color=colors)
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=10)
    ax.set_yticks(range(1, len(ranking) + 1),
                  [t(f"{i} 位 ", f"#{i} ") + t(*EVIDENCE[n]) for i, (n, _) in enumerate(ranking, 1)])
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_xlim(0, 0.15)
    ax.spines["bottom"].set_visible(False)
    ax.set_title(t("順位と類似度(2 論点の質問、青が必要な文書)", "Similarity by rank (two-topic, blue = needed)"))
    t.save(fig, "top_k", t("k を変えると何が変わるか", "What changes with k"), 0.05)


def plot_chunking(data, t):
    chunk = data["chunking"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), sharex="col")
    fig.subplots_adjust(left=0.075, right=0.98, top=0.87, bottom=0.12, wspace=0.16, hspace=0.25)
    sweeps = (
        ("size_sweep", "chunk_size", t("chunk_size(重なりは 1 割)", "chunk_size (overlap = 10%)")),
        ("overlap_sweep", "chunk_overlap", t("chunk_overlap(chunk_size は 15)", "chunk_overlap (chunk_size = 15)")),
    )
    for col, (key, field, xlabel) in enumerate(sweeps):
        rows = chunk[key]
        x = range(len(rows))
        ax = axes[0][col]
        width = 0.36
        for offset, name, color in ((-0.2, "answers_intact", GRAY), (0.2, "answers_retrieved", BLUE)):
            bars = ax.bar([i + offset for i in x], [r[name] for r in rows], width, color=color)
            ax.bar_label(bars, padding=2, fontsize=9)
        ax.set_ylim(0, chunk["questions"] + 2)
        ax.set_yticks(range(0, 13, 3))
        ax.grid(axis="y", color=GRID)
        ax.set_title(t(f"答えの語が残っている質問(全 {chunk['questions']} 問)",
                       f"Questions whose answer survives (of {chunk['questions']})"))
        ax = axes[1][col]
        bars = ax.bar(x, [r["chunks"] for r in rows], 0.6, color=ORANGE)
        ax.bar_label(bars, padding=2, fontsize=9)
        ax.set_title(t("チャンクの数", "Number of chunks"))
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xticks(x, [r[field] for r in rows])
        ax.set_xlabel(xlabel)
    handles = [
        Patch(color=GRAY, label=t("どれかのチャンクに途切れず残っている", "Unbroken in some chunk")),
        Patch(color=BLUE, label=t(f"検索した {chunk['k']} 件の中にある", f"In the {chunk['k']} retrieved chunks")),
    ]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.99, 0.965), ncol=2, frameon=False, fontsize=9)
    t.save(fig, "chunking", t(
        f"チャンクの切り方で何が変わるか(12 件をつないだ {chunk['manual_chars']} 文字)",
        f"Effect of chunking ({chunk['manual_chars']} characters, 12 documents joined)"), 0.04)


def plot_min_score(data, t):
    rows, total = data["min_score"]["sweep"], data["min_score"]["questions"]
    x = range(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))
    fig.subplots_adjust(left=0.045, right=0.985, top=0.77, bottom=0.2, wspace=0.12)
    groups = (
        ("same_words", t("文書と同じ言葉の質問", "Same words as the document"), BLUE),
        ("paraphrased", t("言い換えた質問", "Paraphrased question"), ORANGE),
    )
    panels = (
        ("kept", t(f"正解の文書が渡った質問(全 {total} 問、多いほどよい)",
                   f"Questions that got the right doc (of {total}; higher is better)"), "{:.0f}", total + 1.5),
        ("unrelated", t("1 問あたりに渡った正解以外の文書(少ないほどよい)",
                        "Other docs passed per question (lower is better)"), "{:.2f}", 3.2),
    )
    for ax, (key, title, fmt, top) in zip(axes, panels):
        for offset, (group, _, color) in zip((-0.2, 0.2), groups):
            values = [r[group][key] for r in rows]
            bars = ax.bar([i + offset for i in x], values, 0.36, color=color)
            ax.bar_label(bars, labels=[fmt.format(v) for v in values], padding=2, fontsize=9)
        ax.set_title(title)
        ax.set_ylim(0, top)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xticks(x, [t("なし", "none") if r["min_score"] is None else r["min_score"] for r in rows])
        ax.set_xlabel(t("min_score(コサイン類似度の下限。既定は「なし」)",
                        "min_score (minimum cosine similarity; default: none)"), fontsize=9)
    fig.legend(handles=[Patch(color=c, label=label) for _, label, c in groups], loc="upper right",
               bbox_to_anchor=(0.99, 0.93), ncol=2, frameon=False, fontsize=9)
    t.save(fig, "min_score", t(f"類似度の下限を設けると何が変わるか(k={data['min_score']['k']})",
                               f"Effect of a minimum similarity (k={data['min_score']['k']})"), 0.05)


HYDE_LABEL = {
    "question": ("質問そのもの", "The question itself"),
    "vague": ("仮回答: 文書に固有の語なし", "Hypothetical: no specific words"),
    "one_word": ("仮回答: 「防水性能」", "Hypothetical: \"waterproof\""),
    "two_words": ("仮回答: 「IP67」「防水性能」", "Hypothetical: \"IP67\", \"waterproof\""),
    "specific": ("仮回答: さらに「バッテリー」「3000mAh」", "Hypothetical: also \"battery\", \"3000mAh\""),
}


def plot_hyde(data, t):
    rows = data["hyde"]
    fig, ax = plt.subplots(figsize=(11, 4.7))
    fig.subplots_adjust(left=0.29, right=0.97, top=0.8, bottom=0.2)
    for y, row in enumerate(rows):
        gold, other = row["gold"], row["best_other"]
        ax.plot([gold, other], [y, y], color="#c4c4c4", lw=2, zorder=1)
        ax.scatter(other, y, s=80, color=ORANGE, edgecolor="white", lw=1.5, zorder=2)
        ax.scatter(gold, y, s=80, color=BLUE, edgecolor="white", lw=1.5, zorder=3)
        if abs(gold - other) < 0.05:
            text = t(f"正解 {gold:.3f} / 正解以外 {other:.3f}", f"right {gold:.3f} / other {other:.3f}")
            text += {
                "none": t("(差がつかない)", " (no difference)"),
                "product": t("(僅差で正解が 1 位)", " (right doc 1st, narrowly)"),
            }.get(row["top"], t("(僅差で不正解が 1 位)", " (wrong doc ranks 1st)"))
            ax.text(max(gold, other) + 0.012, y, text, va="center", fontsize=9.5)
        else:
            ax.text(gold + 0.012, y, f"{gold:.3f}", va="center", fontsize=9.5)
            ax.text(other - 0.012, y, f"{other:.3f}", va="center", ha="right", fontsize=9.5)
    ax.set_yticks(range(len(rows)), [t(*HYDE_LABEL[r["key"]]) for r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(-0.02, 0.5)
    ax.grid(axis="x", color=GRID)
    ax.tick_params(length=0)
    ax.set_xlabel(t("コサイン類似度(仮回答は LLM の出力ではなく固定の文)",
                    "Cosine similarity (hypothetical answers are fixed sentences, not LLM output)"), fontsize=9)
    handles = [
        Line2D([], [], marker="o", ls="", ms=9, color=BLUE, label=t("正解の文書(product)", "Right document (product)")),
        Line2D([], [], marker="o", ls="", ms=9, color=ORANGE, label=t("正解以外で最も近い文書", "Closest wrong document")),
    ]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.985, 0.9), ncol=2, frameon=False, fontsize=9)
    t.save(fig, "hyde", t("HyDE: 仮回答が文書の語を言い当てるほど、正解に近づく",
                          "HyDE: the more document words the hypothetical answer hits, the closer it gets"), 0.06)


def plot_recursion(data, t):
    rows = data["recursion_limit"]
    x = range(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    fig.subplots_adjust(left=0.03, right=0.985, top=0.81, bottom=0.2, wspace=0.08)
    panels = (
        ("llm_calls_until_stop", t("止まらない LLM が例外で止まるまでの呼び出し", "Calls before a runaway LLM is stopped")),
        ("max_tool_rounds_that_finish", t("完走できるツール呼び出しの最大数", "Most tool calls that still finish")),
    )
    for ax, (key, title) in zip(axes, panels):
        colors = [BLUE if r["limit"] == 10 else "#b6d5f8" for r in rows]
        bars = ax.bar(x, [r[key] for r in rows], 0.6, color=colors)
        ax.bar_label(bars, padding=2, fontsize=10)
        ax.set_xticks(x, [r["limit"] for r in rows])
        ax.set_xlabel(t("RECURSION_LIMIT(濃い色が既定の 10)", "RECURSION_LIMIT (dark = the default, 10)"), fontsize=9)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_title(title)
    t.save(fig, "agentic_limit", t("Agentic RAG の上限を変えると", "Changing the limit of Agentic RAG"), 0.05)


def main():
    data = json.loads(DATA.read_text(encoding="utf-8"))
    IMG.mkdir(parents=True, exist_ok=True)
    for code in ("ja", "en"):
        t = Lang(code)
        for plot in (plot_flows, plot_branches, plot_calls, plot_evidence,
                     plot_top_k, plot_min_score, plot_chunking, plot_hyde, plot_recursion):
            plot(data, t)


if __name__ == "__main__":
    main()
