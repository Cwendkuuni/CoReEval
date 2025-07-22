# stats/rq3_3_aspect_coverage.py

import pandas as pd
import plotly.express as px
import plotly.io as pio
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
pio.kaleido.scope.mathjax = None

DIR_TEMPLATES = Path("aspect_results")
DIR_TEMPLATES2 = Path("aspect_results_templates2")
OUTPUT_DIR = Path("rq3_results/aspect_coverage")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CODE_ASPECTS = ["structure", "nesting", "goal", "length", "inline", "flow"]
TEST_ASPECTS = ["structure", "naming", "assertions", "code_size", "purpose", "fixture"]

ASPECT_LABELS = {
    "structure": "Structure", "nesting": "Nesting", "goal": "Goal", "length": "Length",
    "inline": "Inline Actions", "flow": "Reading Flow", "naming": "Test Names",
    "assertions": "Assertions", "code_size": "Test Code Size",
    "purpose": "Purpose Clarity", "fixture": "Fixture Simplicity"
}

def load_and_label(dir_path: Path, label: str) -> pd.DataFrame:
    files = list(dir_path.glob("aspect_mentions_*.csv"))
    return pd.concat(
        [pd.read_csv(f, on_bad_lines='skip').assign(group=label) for f in files],
        ignore_index=True
    )

def process(df, lang, code_type):
    aspects = TEST_ASPECTS if code_type == "test" else CODE_ASPECTS
    df = df[(df["language"] == lang) & (df["code_type"] == code_type)]
    results = []
    for group in ["templates", "templates-2"]:
        df_group = df[df["group"] == group]
        total = len(df_group)
        for aspect in aspects:
            count = df_group[aspect].sum()
            ratio = count / total if total > 0 else 0
            results.append({
                "group": group,
                "language": lang,
                "code_type": code_type,
                "aspect": ASPECT_LABELS[aspect],
                "percentage": round(100 * ratio, 2)
            })
    return pd.DataFrame(results)

def main():
    df1 = load_and_label(DIR_TEMPLATES, "templates")
    df2 = load_and_label(DIR_TEMPLATES2, "templates-2")
    df = pd.concat([df1, df2], ignore_index=True)

    all_results = []
    for lang, code_type in [("java", "code"), ("java", "test"), ("python", "code"), ("cuda", "code")]:
        df_part = process(df, lang, code_type)
        all_results.append(df_part)

        fig = px.bar(
            df_part, x="aspect", y="percentage", color="group", barmode="group",
            text="percentage", title=f"Aspect Coverage – {lang.upper()} / {code_type.upper()}",
            labels={"aspect": "Aspect", "percentage": "% Mentioned"}
        )
        fig.update_traces(textposition="outside")
        fig.write_image(OUTPUT_DIR / f"aspect_coverage_{lang}_{code_type}.pdf")
        fig.write_html(OUTPUT_DIR / f"aspect_coverage_{lang}_{code_type}.html")

    final_df = pd.concat(all_results, ignore_index=True)
    final_df.to_csv(OUTPUT_DIR / "aspect_coverage_summary.csv", index=False)
    logging.info("RQ3.3 aspect coverage analysis completed.")

if __name__ == "__main__":
    main()

