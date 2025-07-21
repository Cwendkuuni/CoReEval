# rq3_3_aspect_coverage.py

import pandas as pd
import plotly.express as px
from pathlib import Path

import pandas as pd
import plotly.express as px
from pathlib import Path
import plotly.io as pio

# Désactivation MathJax pour les exports Kaleido
pio.kaleido.scope.mathjax = None

# === Configuration des chemins ===
DIR_TEMPLATES = Path("aspect_results")
DIR_TEMPLATES2 = Path("aspect_results_templates2")
OUTPUT_DIR = Path("rq3_results/aspect_coverage")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Aspects humains à surveiller
CODE_ASPECTS = ["structure", "nesting", "goal", "length", "inline", "flow"]
TEST_ASPECTS = ["structure", "naming", "assertions", "code_size", "purpose", "fixture"]

ASPECT_LABELS = {
    "structure": "Structure",
    "nesting": "Nesting",
    "goal": "Goal",
    "length": "Length",
    "inline": "Inline Actions",
    "flow": "Reading Flow",
    "naming": "Test Names",
    "assertions": "Assertions",
    "code_size": "Test Code Size",
    "purpose": "Purpose Clarity",
    "fixture": "Fixture Simplicity"
}

def load_and_label(csv_dir: Path, group_label: str) -> pd.DataFrame:
    all_files = list(csv_dir.glob("aspect_mentions_*.csv"))
    dfs = []
    for file in all_files:
        #df = pd.read_csv(file)
        df = pd.read_csv(file, on_bad_lines='skip')  # ou 'warn' si tu veux voir les lignes ignorées

        df["group"] = group_label
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)

def process_aspect_coverage(df, language, code_type):
    if code_type == "test":
        aspects = TEST_ASPECTS
    else:
        aspects = CODE_ASPECTS

    df = df[(df["language"] == language) & (df["code_type"] == code_type)]

    results = []
    for group in ["templates", "templates-2"]:
        df_group = df[df["group"] == group]
        total = len(df_group)
        for aspect in aspects:
            count = df_group[aspect].sum()
            ratio = count / total if total > 0 else 0
            results.append({
                "group": group,
                "language": language,
                "code_type": code_type,
                "aspect": ASPECT_LABELS[aspect],
                "percentage": round(100 * ratio, 2)
            })

    return pd.DataFrame(results)

def main():
    print("📥 Loading extractions from both groups...")
    df_templates = load_and_label(DIR_TEMPLATES, "templates")
    df_templates2 = load_and_label(DIR_TEMPLATES2, "templates-2")
    df_all = pd.concat([df_templates, df_templates2], ignore_index=True)

    tasks = [
        ("java", "code"),
        ("java", "test"),
        ("python", "code"),
        ("cuda", "code")
    ]

    all_results = []
    for language, code_type in tasks:
        df_part = process_aspect_coverage(df_all, language, code_type)
        all_results.append(df_part)

        title = f"Aspect Mentions – {language.upper()} / {code_type.upper()}"
        fig = px.bar(
            df_part,
            x="aspect",
            y="percentage",
            color="group",
            barmode="group",
            text="percentage",
            title=title,
            labels={"aspect": "Aspect", "percentage": "% Mentioned", "group": "Prompt Type"}
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(
            yaxis_title="% of Reasonings Mentioning the Aspect",
            xaxis_title="Aspect",
            uniformtext_minsize=8,
            uniformtext_mode="hide"
        )

        # Export
        fig.write_image(OUTPUT_DIR / f"aspect_coverage_{language}_{code_type}.pdf")
        fig.write_html(OUTPUT_DIR / f"aspect_coverage_{language}_{code_type}.html")

    final_df = pd.concat(all_results, ignore_index=True)
    final_df.to_csv(OUTPUT_DIR / "aspect_coverage_summary.csv", index=False)
    print(f"\n✅ All results saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
