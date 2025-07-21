# compute_correlations.py

import pandas as pd
from pathlib import Path
from scipy.stats import pearsonr, spearmanr

# === CONFIGURATION ===
INPUT_CSV = "aggregated_stats/all_readability_scores.csv"
OUTPUT_DIR = Path("correlation_results")
OUTPUT_DIR.mkdir(exist_ok=True)

LANGUAGES = ["java", "python", "cuda"]
SOURCE_PAIRS = [("LLM", "HUMAN"), ("LLM", "SCALABRINO"), ("HUMAN", "SCALABRINO")]

def compute_pairwise_corr(df, lang, src1, src2):
    df_lang = df[df["language"] == lang]

    # Vérifier que les deux sources existent
    if src1 not in df_lang["source"].unique() or src2 not in df_lang["source"].unique():
        return {
            "language": lang,
            "source_1": src1,
            "source_2": src2,
            "count": 0,
            "pearson": None,
            "spearman": None,
        }

    # Pivot table pour comparer les scores
    pivot = df_lang[df_lang["source"].isin([src1, src2])].pivot_table(
        index="snippet_id", columns="source", values="score", aggfunc="first"
    )
    pivot = pivot.dropna()

    if len(pivot) < 2:
        return {
            "language": lang,
            "source_1": src1,
            "source_2": src2,
            "count": len(pivot),
            "pearson": None,
            "spearman": None,
        }

    pearson_corr, _ = pearsonr(pivot[src1], pivot[src2])
    spearman_corr, _ = spearmanr(pivot[src1], pivot[src2])

    return {
        "language": lang,
        "source_1": src1,
        "source_2": src2,
        "count": len(pivot),
        "pearson": round(pearson_corr, 4),
        "spearman": round(spearman_corr, 4),
    }

def main():
    print("📥 Loading input data...")
    df = pd.read_csv(INPUT_CSV)

    all_results = []

    print("📊 Computing correlations...")
    for lang in LANGUAGES:
        for src1, src2 in SOURCE_PAIRS:
            result = compute_pairwise_corr(df, lang, src1, src2)
            if result["count"] == 0:
                print(f"⚠️ Skipping {src1} vs {src2} for {lang} (not enough data)")
            all_results.append(result)

    df_results = pd.DataFrame(all_results)

    for lang in LANGUAGES:
        df_lang = df_results[df_results["language"] == lang]
        output_file = OUTPUT_DIR / f"correlations_{lang}.csv"
        df_lang.to_csv(output_file, index=False)
        print(f"📦 Saved correlations for {lang} → {output_file}")

    print("✅ All correlations computed.")

if __name__ == "__main__":
    main()

