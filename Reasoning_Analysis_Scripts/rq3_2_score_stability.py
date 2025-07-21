# rq3_2_score_stability.py

import pandas as pd
from pathlib import Path
from scipy.stats import mannwhitneyu

def compute_variance_summary(df_llm, group_name, subset_name, filters=None):
    if filters:
        for col, val in filters.items():
            df_llm = df_llm[df_llm[col] == val]

    df_group = df_llm[df_llm["group"] == group_name]
    grouped = df_group.groupby("snippet_id")["score"].std().dropna()

    records = [
        {"group": group_name, "subset": subset_name, "snippet_id": sid, "score_std": std}
        for sid, std in grouped.items()
    ]

    return records

def mann_whitney_test(values1, values2):
    stat, p = mannwhitneyu(values1, values2, alternative="greater")
    return stat, p

def main():
    print("📥 Loading data...")
    input_path = Path("aggregated_stats/all_readability_scores.csv")
    df = pd.read_csv(input_path)
    df_llm = df[df["source"] == "LLM"].copy()

    results = []
    comparisons = []

    # === Partie 1 : Global
    for group in ["templates", "templates-2"]:
        records = compute_variance_summary(df_llm, group, "GLOBAL")
        results.extend(records)

    # === Partie 2 : Java uniquement - code vs test
    for group in ["templates", "templates-2"]:
        for code_type in ["code", "test"]:
            filters = {"language": "java", "code_type": code_type}
            subset = f"JAVA-{code_type.upper()}"
            records = compute_variance_summary(df_llm, group, subset, filters)
            results.extend(records)

    df_var = pd.DataFrame(results)

    # === Résumé statistique
    summary = df_var.groupby(["group", "subset"])["score_std"].agg(["mean", "std", "count"]).reset_index()

    # === Comparaisons Mann–Whitney
    subsets = df_var["subset"].unique()
    mw_results = []

    for subset in subsets:
        std_t1 = df_var[(df_var["group"] == "templates") & (df_var["subset"] == subset)]["score_std"]
        std_t2 = df_var[(df_var["group"] == "templates-2") & (df_var["subset"] == subset)]["score_std"]

        if not std_t1.empty and not std_t2.empty:
            stat, p = mann_whitney_test(std_t1, std_t2)
            significance = "✅" if p < 0.05 else "❌"
            mw_results.append({
                "subset": subset,
                "U_statistic": round(stat, 4),
                "p_value": round(p, 6),
                "significant": significance
            })

    df_mw = pd.DataFrame(mw_results)

    # === Sauvegarde
    output_dir = Path("rq3_results")
    output_dir.mkdir(exist_ok=True)
    df_var.to_csv(output_dir / "score_std_by_snippet.csv", index=False)
    summary.to_csv(output_dir / "score_stability_summary.csv", index=False)
    df_mw.to_csv(output_dir / "score_stability_mannwhitney.csv", index=False)

    # === Affichage
    print("\n✅ Résultats sauvegardés dans:")
    print("  • score_std_by_snippet.csv")
    print("  • score_stability_summary.csv")
    print("  • score_stability_mannwhitney.csv")

    print("\n📊 Résumé statistique :")
    print(summary)

    print("\n📈 Résultats Mann–Whitney :")
    print(df_mw)

if __name__ == "__main__":
    main()

# #################GOOD BON SANS LASPECT CODE/TEST
# # rq3_2_score_stability.py

# import pandas as pd
# from pathlib import Path
# from scipy.stats import mannwhitneyu

# def main():
#     print("📥 Loading data...")
#     input_path = Path("aggregated_stats/all_readability_scores.csv")
#     df = pd.read_csv(input_path)

#     # Garder uniquement les scores LLM
#     df_llm = df[df["source"] == "LLM"].copy()

#     # Grouper par group (templates vs templates-2) et snippet_id
#     variances = []
#     for group in ["templates", "templates-2"]:
#         df_group = df_llm[df_llm["group"] == group]
#         grouped = df_group.groupby("snippet_id")["score"].std().dropna()
#         for snippet_id, std in grouped.items():
#             variances.append({
#                 "group": group,
#                 "snippet_id": snippet_id,
#                 "score_std": std
#             })

#     df_var = pd.DataFrame(variances)

#     # Résumé statistique
#     summary = df_var.groupby("group")["score_std"].agg(["mean", "std", "count"]).reset_index()

#     # Test de Mann–Whitney
#     std_templates = df_var[df_var["group"] == "templates"]["score_std"]
#     std_templates2 = df_var[df_var["group"] == "templates-2"]["score_std"]

#     stat, p_value = mannwhitneyu(std_templates, std_templates2, alternative='greater')  # Hypothèse : templates > templates-2

#     # Sauvegarde
#     output_dir = Path("rq3_results")
#     output_dir.mkdir(exist_ok=True)
#     df_var.to_csv(output_dir / "score_std_by_snippet.csv", index=False)
#     summary.to_csv(output_dir / "score_stability_summary.csv", index=False)

#     print("\n✅ Score stability comparison saved to:")
#     print("  • score_std_by_snippet.csv")
#     print("  • score_stability_summary.csv")

#     print("\n📊 Résumé statistique :")
#     print(summary)

#     print("\n📈 Mann–Whitney U test:")
#     print(f"  - U statistic: {stat:.4f}")
#     print(f"  - p-value: {p_value:.6f}")
#     if p_value < 0.05:
#         print("  ✅ Différence significative: prompts human-centric réduisent la variance.")
#     else:
#         print("  ❌ Pas de différence significative détectée.")

# if __name__ == "__main__":
#     main()

