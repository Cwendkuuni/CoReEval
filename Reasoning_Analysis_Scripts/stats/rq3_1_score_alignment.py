# stats/rq3_1_score_alignment.py

import pandas as pd
import numpy as np
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)

def compute_mae(df_llm, df_human):
    merged = df_llm.merge(df_human, on="snippet_id", suffixes=("_llm", "_human"))
    merged["abs_error"] = (merged["score_llm"] - merged["score_human"]).abs()
    return merged["abs_error"].mean(), merged["abs_error"].std(), len(merged)

def main():
    df = pd.read_csv("aggregated_stats/all_readability_scores.csv")
    df_llm = df[df["source"] == "LLM"].copy().rename(columns={"score": "score_llm"})
    df_human = df[df["source"] == "HUMAN"][["snippet_id", "score"]].drop_duplicates()
    df_human = df_human.rename(columns={"score": "score_human"})

    results = []
    for group in ["templates", "templates-2"]:
        df_group = df_llm[df_llm["group"] == group]
        mae, std, count = compute_mae(df_group, df_human)
        results.append({"group": group, "subset": "GLOBAL", "mae_mean": mae, "mae_std": std, "count": count})

        for code_type in ["code", "test"]:
            df_filtered = df_group[(df_group["language"] == "java") & (df_group["code_type"] == code_type)]
            mae, std, count = compute_mae(df_filtered, df_human)
            results.append({
                "group": group,
                "subset": f"JAVA-{code_type.upper()}",
                "mae_mean": mae,
                "mae_std": std,
                "count": count
            })

    df_out = pd.DataFrame(results)
    out_path = Path("rq3_results/score_alignment_comparison.csv")
    out_path.parent.mkdir(exist_ok=True)
    df_out.to_csv(out_path, index=False)
    logging.info(f"Saved to {out_path}")

if __name__ == "__main__":
    main()

