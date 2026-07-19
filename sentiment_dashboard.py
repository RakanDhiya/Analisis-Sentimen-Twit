"""
Dashboard visualisasi hasil analisis sentimen "Tech Winter".

Alur:
1. get_tweets.py     -> ambil tweet via Tweepy, simpan sentiment_analysis_results.csv
2. sentiment_dashboard.py (file ini) -> baca CSV itu dan tampilkan satu
   dashboard berisi beberapa visualisasi sekaligus, bukan cuma satu pie
   chart / satu bar chart terpisah seperti sebelumnya.

Visualisasi yang ditampilkan:
- 3 kartu ringkasan (total tweet, rata-rata skor, sentimen dominan)
- Donut chart  -> proporsi Positif / Netral / Negatif
- Bar chart    -> jumlah tweet per kategori
- Histogram    -> distribusi skor polaritas (-1 s.d. 1)
- Horizontal bar -> kata yang paling sering muncul

Jalankan:
    python sentiment_dashboard.py
"""

import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- config --
CSV_PATH = "sentiment_analysis_results.csv"
OUTPUT_PATH = "sentiment_dashboard.png"
QUERY_LABEL = "Tech Winter"

COLORS = {
    "Positif": "#2FB380",
    "Netral": "#F2B134",
    "Negatif": "#E5484D",
}
CATEGORY_ORDER = ["Positif", "Netral", "Negatif"]

BG = "#F7F8FA"
CARD_BG = "#FFFFFF"
TEXT = "#1E2430"
TEXT_MUTED = "#6B7684"

STOPWORDS = {
    "the",
    "a",
    "an",
    "is",
    "are",
    "was",
    "were",
    "and",
    "or",
    "but",
    "to",
    "of",
    "in",
    "on",
    "for",
    "with",
    "this",
    "that",
    "it",
    "at",
    "as",
    "be",
    "by",
    "from",
    "i",
    "you",
    "we",
    "they",
    "he",
    "she",
    "will",
    "just",
    "yang",
    "di",
    "ke",
    "dan",
    "itu",
    "ini",
    "ada",
    "dengan",
    "untuk",
    "juga",
    "akan",
    "tidak",
    "rt",
    "amp",
    "https",
    "http",
    "co",
}


# helpers 
def classify_sentiment(score):
    if score > 0:
        return "Positif"
    elif score < 0:
        return "Negatif"
    return "Netral"


def top_words(tweets, n=10):
    words = []
    for t in tweets:
        tokens = re.findall(r"[a-zA-Z']+", str(t).lower())
        words.extend(w for w in tokens if w not in STOPWORDS and len(w) > 2)
    return Counter(words).most_common(n)


def stat_card(ax, title, value, subtitle, color):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(
        plt.Rectangle(
            (0, 0),
            1,
            1,
            transform=ax.transAxes,
            facecolor=CARD_BG,
            edgecolor="#E5E7EB",
            linewidth=1,
            zorder=0,
        )
    )
    ax.text(
        0.08,
        0.72,
        title.upper(),
        fontsize=10,
        fontweight="bold",
        color=TEXT_MUTED,
        ha="left",
        va="center",
    )
    ax.text(
        0.08,
        0.38,
        value,
        fontsize=26,
        fontweight="bold",
        color=color,
        ha="left",
        va="center",
    )
    ax.text(0.08, 0.14, subtitle, fontsize=9, color=TEXT_MUTED, ha="left", va="center")


# dashboard 
def build_dashboard(df):
    df = df.copy()
    df["Kategori"] = df["Sentiment"].apply(classify_sentiment)
    counts = df["Kategori"].value_counts().reindex(CATEGORY_ORDER, fill_value=0)

    total = len(df)
    avg_score = df["Sentiment"].mean()
    dominant = counts.idxmax()

    fig = plt.figure(figsize=(15, 10), facecolor=BG)
    gs = fig.add_gridspec(
        3,
        3,
        height_ratios=[0.5, 1.3, 1.3],
        hspace=0.55,
        wspace=0.35,
        left=0.05,
        right=0.97,
        top=0.90,
        bottom=0.06,
    )

    fig.suptitle(
        f"Dashboard Analisis Sentimen — \u201c{QUERY_LABEL}\u201d",
        fontsize=20,
        fontweight="bold",
        color=TEXT,
        x=0.05,
        ha="left",
    )
    fig.text(
        0.05,
        0.925,
        f"Berdasarkan {total} tweet yang dianalisis dengan TextBlob",
        fontsize=11,
        color=TEXT_MUTED,
        ha="left",
    )

    # row 0: summary cards 
    ax_card1 = fig.add_subplot(gs[0, 0])
    stat_card(ax_card1, "Total Tweet", f"{total:,}", "tweet dianalisis", TEXT)

    ax_card2 = fig.add_subplot(gs[0, 1])
    avg_color = (
        COLORS["Positif"]
        if avg_score > 0
        else COLORS["Negatif"] if avg_score < 0 else COLORS["Netral"]
    )
    stat_card(
        ax_card2, "Rata-rata Skor", f"{avg_score:+.3f}", "skala -1 s.d. 1", avg_color
    )

    ax_card3 = fig.add_subplot(gs[0, 2])
    dom_pct = counts[dominant] / total * 100 if total else 0
    stat_card(
        ax_card3,
        "Sentimen Dominan",
        dominant,
        f"{dom_pct:.1f}% dari total",
        COLORS[dominant],
    )

    # row 1: donut + bar chart 
    ax_donut = fig.add_subplot(gs[1, 0])
    wedges, _ = ax_donut.pie(
        counts.values,
        colors=[COLORS[c] for c in CATEGORY_ORDER],
        startangle=90,
        wedgeprops=dict(width=0.42, edgecolor=BG, linewidth=3),
    )
    ax_donut.text(
        0,
        0.06,
        f"{total}",
        ha="center",
        va="center",
        fontsize=20,
        fontweight="bold",
        color=TEXT,
    )
    ax_donut.text(
        0, -0.16, "tweet", ha="center", va="center", fontsize=10, color=TEXT_MUTED
    )
    ax_donut.set_title(
        "Proporsi Sentimen", fontsize=12, fontweight="bold", color=TEXT, pad=14
    )
    ax_donut.legend(
        [
            f"{c} ({counts[c] / total * 100:.1f}%)" if total else c
            for c in CATEGORY_ORDER
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=1,
        frameon=False,
        fontsize=9,
    )

    ax_bar = fig.add_subplot(gs[1, 1:])
    bars = ax_bar.bar(
        CATEGORY_ORDER,
        counts.values,
        color=[COLORS[c] for c in CATEGORY_ORDER],
        width=0.55,
        edgecolor="none",
    )
    for bar, val in zip(bars, counts.values):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(counts.values) * 0.02,
            str(val),
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color=TEXT,
        )
    ax_bar.set_title(
        "Jumlah Tweet per Kategori", fontsize=12, fontweight="bold", color=TEXT, pad=14
    )
    ax_bar.set_ylabel("Jumlah tweet", fontsize=10, color=TEXT_MUTED)
    ax_bar.spines[["top", "right", "left"]].set_visible(False)
    ax_bar.tick_params(axis="both", colors=TEXT_MUTED, labelsize=10)
    ax_bar.set_facecolor(BG)
    ax_bar.grid(axis="y", color="#E5E7EB", linewidth=0.8, zorder=0)
    ax_bar.set_axisbelow(True)

    # row 2: histogram + top words
    ax_hist = fig.add_subplot(gs[2, 0:2])
    bin_edges = np.linspace(-1, 1, 21)
    values, edges, patches = ax_hist.hist(
        df["Sentiment"], bins=bin_edges, edgecolor=BG, linewidth=1
    )
    for edge, patch in zip(edges[:-1], patches):
        center = edge + (edges[1] - edges[0]) / 2
        patch.set_facecolor(
            COLORS["Positif"]
            if center > 0.02
            else COLORS["Negatif"] if center < -0.02 else COLORS["Netral"]
        )
    ax_hist.axvline(0, color=TEXT, linewidth=1, linestyle="--", alpha=0.4)
    ax_hist.set_title(
        "Distribusi Skor Polaritas", fontsize=12, fontweight="bold", color=TEXT, pad=14
    )
    ax_hist.set_xlabel(
        "Skor sentimen (negatif \u2190 \u2192 positif)", fontsize=10, color=TEXT_MUTED
    )
    ax_hist.set_ylabel("Jumlah tweet", fontsize=10, color=TEXT_MUTED)
    ax_hist.spines[["top", "right", "left"]].set_visible(False)
    ax_hist.tick_params(axis="both", colors=TEXT_MUTED, labelsize=9)
    ax_hist.set_facecolor(BG)
    ax_hist.grid(axis="y", color="#E5E7EB", linewidth=0.8, zorder=0)
    ax_hist.set_axisbelow(True)

    ax_words = fig.add_subplot(gs[2, 2])
    words = top_words(df["Tweet"], n=8)
    if words:
        labels, freqs = zip(*words[::-1])
        ax_words.barh(labels, freqs, color="#2563EB", height=0.6)
        for i, v in enumerate(freqs):
            ax_words.text(
                v + max(freqs) * 0.02, i, str(v), va="center", fontsize=9, color=TEXT
            )
    ax_words.set_title(
        "Kata Paling Sering Muncul", fontsize=12, fontweight="bold", color=TEXT, pad=14
    )
    ax_words.spines[["top", "right"]].set_visible(False)
    ax_words.tick_params(axis="both", colors=TEXT_MUTED, labelsize=9)
    ax_words.set_facecolor(BG)
    ax_words.grid(axis="x", color="#E5E7EB", linewidth=0.8, zorder=0)
    ax_words.set_axisbelow(True)

    for ax in fig.axes:
        ax.set_facecolor(BG if ax not in (ax_card1, ax_card2, ax_card3) else CARD_BG)

    fig.savefig(OUTPUT_PATH, dpi=180, facecolor=BG)
    print(f"Dashboard tersimpan sebagai {OUTPUT_PATH}")
    plt.show()


def main():
    df = pd.read_csv(CSV_PATH)
    if df.empty:
        print("File CSV kosong, tidak ada data untuk divisualisasikan.")
        return
    build_dashboard(df)


if __name__ == "__main__":
    main()
