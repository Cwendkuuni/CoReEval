# rq3_1_score_alignment.py

import pandas as pd
import numpy as np
from pathlib import Path

def compute_mae(df_llm, df_human):
    merged = df_llm.merge(df_human, on="snippet_id", suffixes=("_llm", "_human"))
    merged["abs_error"] = (merged["score_llm"] - merged["score_human"]).abs()
    mae = merged["abs_error"].mean()
    std = merged["abs_error"].std()
    count = len(merged)
    return mae, std, count

def main():
    print("📥 Loading data...")
    input_path = Path("aggregated_stats/all_readability_scores.csv")
    df = pd.read_csv(input_path)

    # === Séparer les scores LLM et humains ===
    df_llm = df[df["source"] == "LLM"].copy()
    df_llm = df_llm.rename(columns={"score": "score_llm"})

    df_human = (
        df[df["source"] == "HUMAN"][["snippet_id", "score"]]
        .drop_duplicates("snippet_id")
        .rename(columns={"score": "score_human"})
    )

    results = []

    # === Partie 1 : Comparaison globale templates vs templates-2 ===
    for group in ["templates", "templates-2"]:
        df_group = df_llm[df_llm["group"] == group]
        mae, std, count = compute_mae(df_group, df_human)
        results.append({
            "group": group,
            "subset": "GLOBAL",
            "mae_mean": round(mae, 4),
            "mae_std": round(std, 4),
            "count": count
        })

    # === Partie 2 : Comparaison ciblée Java - Code vs Test ===
    for group in ["templates", "templates-2"]:
        for code_type in ["code", "test"]:
            df_group = df_llm[
                (df_llm["group"] == group) &
                (df_llm["language"] == "java") &
                (df_llm["code_type"] == code_type)
            ]
            mae, std, count = compute_mae(df_group, df_human)
            results.append({
                "group": group,
                "subset": f"JAVA-{code_type.upper()}",
                "mae_mean": round(mae, 4),
                "mae_std": round(std, 4),
                "count": count
            })

    # === Sauvegarde ===
    output_df = pd.DataFrame(results)
    output_dir = Path("rq3_results")
    output_dir.mkdir(exist_ok=True)
    output_file = output_dir / "score_alignment_comparison.csv"
    output_df.to_csv(output_file, index=False)

    print(f"\n✅ Score alignment comparison saved to: {output_file}\n")
    print("📊 Résumé :")
    print(output_df)

if __name__ == "__main__":
    main()

#################GOOD BON SANS LASPECT CODE/TEST
# # rq3_1_score_alignment.py

# import pandas as pd
# import numpy as np
# from pathlib import Path

# def compute_mae(df_llm, df_human):
#     # Merge on snippet_id
#     merged = df_llm.merge(df_human, on="snippet_id", suffixes=("_llm", "_human"))
#     merged["abs_error"] = (merged["score_llm"] - merged["score_human"]).abs()
#     mae = merged["abs_error"].mean()
#     std = merged["abs_error"].std()
#     count = len(merged)
#     return mae, std, count

# def main():
#     print("📥 Loading data...")
#     input_path = Path("aggregated_stats/all_readability_scores.csv")
#     df = pd.read_csv(input_path)

#     # Séparer les scores LLM
#     df_llm = df[df["source"] == "LLM"].copy()
#     df_llm = df_llm.rename(columns={"score": "score_llm"})

#     # Score humain unique
#     df_human = (
#         df[df["source"] == "HUMAN"][["snippet_id", "score"]]
#         .drop_duplicates("snippet_id")
#         .rename(columns={"score": "score_human"})
#     )

#     results = []

#     for group in ["templates", "templates-2"]:
#         df_group = df_llm[df_llm["group"] == group]
#         mae, std, count = compute_mae(df_group, df_human)
#         results.append({
#             "group": group,
#             "mae_mean": round(mae, 4),
#             "mae_std": round(std, 4),
#             "count": count
#         })

#     output_df = pd.DataFrame(results)
#     output_dir = Path("rq3_results")
#     output_dir.mkdir(exist_ok=True)
#     output_file = output_dir / "score_alignment_comparison.csv"
#     output_df.to_csv(output_file, index=False)

#     print(f"\n✅ Score alignment comparison saved to: {output_file}\n")
#     print("📊 Résumé :")
#     print(output_df)

# if __name__ == "__main__":
#     main()

