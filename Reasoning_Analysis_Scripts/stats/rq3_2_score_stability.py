# stats/rq3_2_score_stability.py

import pandas as pd
import logging
from pathlib import Path
from scipy.stats import mannwhitneyu

logging.basicConfig(level=logging.INFO)

def compute_variance_summary(df_llm, group, subset, filters=None):
    if filters:
        for col, val in filters.items():
            df_llm = df_llm[df_llm[col] == val]
    df_group = df_llm[df_llm["group"] == group]
    grouped = df_group.groupby("snippet_id")["score"].std().dropna()
    return [{"group": group, "subset": subset, "snippet_id": sid, "score_std": std} for sid, std in grouped.items()]

def main():
    df = pd.read_csv("aggregated_stats/all_readability_scores.csv")
    df_llm = df[df["source"] == "LLM"].copy()

    results = []
    for group in ["templates", "templates-2"]:
        results.extend(compute_variance_summary(df_llm, group, "GLOBAL"))
        for code_type in ["code", "test"]:
            filters = {"language": "java", "code_type": code_type}
            results.extend(compute_variance_summary(df_llm, group, f"JAVA-{code_type.upper()}", filters))

    df_var = pd.DataFrame(results)
    summary = df_var.groupby(["group", "subset"])["score_std"].agg(["mean", "std", "count"]).reset_index()

    # Mann–Whitney U test
    mw_results = []
    for subset in df_var["subset"].unique():
        t1 = df_var[(df_var["group"] == "templates") & (df_var["subset"] == subset)]["score_std"]
        t2 = df_var[(df_var["group"] == "templates-2") & (df_var["subset"] == subset)]["score_std"]
        if not t1.empty and not t2.empty:
            stat, p = mannwhitneyu(t1, t2, alternative="greater")
            mw_results.append({
                "subset": subset,
                "U_statistic": stat,
                "p_value": p,
                "significant": p < 0.05
            })

    df_mw = pd.DataFrame(mw_results)

    output_dir = Path("rq3_results")
    output_dir.mkdir(exist_ok=True)
    df_var.to_csv(output_dir / "score_std_by_snippet.csv", index=False)
    summary.to_csv(output_dir / "score_stability_summary.csv", index=False)
    df_mw.to_csv(output_dir / "score_stability_mannwhitney.csv", index=False)
    logging.info("All RQ3.2 outputs saved.")

if __name__ == "__main__":
    main()

