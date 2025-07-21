import os
import json
import pandas as pd
import plotly.express as px
import scipy.stats as stats
from pathlib import Path
from glob import glob


#/home/e113/Documents/READABILITY-PROJECT/CLEAN/FOR-GITHUB/READABILITY-LLM-API-SCRIPTS-FOR-SERVER-V3/Results_Outputs
# === CONFIGURATION ===
LLM_ROOT = Path("/home/e113/Documents/READABILITY-PROJECT/CLEAN/FOR-GITHUB/READABILITY-LLM-API-SCRIPTS-FOR-SERVER-V3/Results_Outputs/templates")
SCALABRINO_ROOT = Path("/home/e113/Documents/READABILITY-PROJECT/CLEAN/FOR-GITHUB/READABILITY-LLM-API-SCRIPTS-FOR-SERVER-V3/Results_Outputs/scalabrino_direct")
OUTPUT_STATS = Path("aggregated_stats")
OUTPUT_PLOTS = Path("plots_comparison")
EXCLUDED_MODELS = {"GEMINI", "LLAMA", "LLAMA3-LOCAL"}

##########################################################################################################

######DON'T USE NOT GOOD AT ALL!!!!!!

# ####################################################################################################################################################################################################
import os
import json
import pandas as pd
import plotly.express as px
import plotly.io as pio
from pathlib import Path
from scipy.stats import pearsonr, spearmanr, kendalltau
from collections import defaultdict
from tqdm import tqdm

RESULTS_ROOT = "/home/e113/Documents/READABILITY-PROJECT/CLEAN/FOR-GITHUB/READABILITY-LLM-API-SCRIPTS-FOR-SERVER-V3/Results_Outputs"
SCALABRINO_DIR = os.path.join(RESULTS_ROOT, "scalabrino_direct")
OUTPUT_CSV_DIR = "aggregated_stats"
OUTPUT_PLOT_DIR = "plots_comparison"
Path(OUTPUT_CSV_DIR).mkdir(exist_ok=True)
Path(OUTPUT_PLOT_DIR).mkdir(exist_ok=True)

def load_json_files(root_dir, source):
    rows = []
    for dirpath, _, filenames in os.walk(root_dir):
        for f in filenames:
            if not f.endswith(".json"):
                continue
            path = os.path.join(dirpath, f)
            try:
                data = json.load(open(path))
                score = data.get("normalized_score")
                if score in [None, "N/A"]:
                    continue
                score = float(score)
                snippet_id = Path(f).stem.replace("_output-it-", "-")
                likert = data.get("likert_category", "unknown")
                model = path.split(os.sep)[-6] if source == "LLM" else source
                code_type = "test" if "/Test/" in path else "code"
                language = "java" if "/java/" in path else "python" if "/python/" in path else "cuda"
                rows.append({
                    "snippet_id": snippet_id,
                    "score": score,
                    "likert": likert,
                    "source": source,
                    "model": model.upper(),
                    "code_type": code_type,
                    "language": language
                })
            except Exception as e:
                print(f"❌ Error in {path}: {e}")
    return rows

def load_scalabrino():
    rows = []
    for dataset in os.listdir(SCALABRINO_DIR):
        for language in os.listdir(os.path.join(SCALABRINO_DIR, dataset)):
            for code_type in os.listdir(os.path.join(SCALABRINO_DIR, dataset, language)):
                path = os.path.join(SCALABRINO_DIR, dataset, language, code_type, "SCALABRINO", "Iteration-1")
                rows += load_json_files(path, "SCALABRINO")
    return rows

def plot_boxplot(df, by, filename, title):
    fig = px.box(df, x=by, y="score", color=by, points="outliers", title=title)
    pio.write_image(fig, os.path.join(OUTPUT_PLOT_DIR, filename))

def plot_likert_distribution(df):
    count_df = df.groupby(["source", "likert"]).size().reset_index(name="count")
    total_df = count_df.groupby("source")["count"].transform("sum")
    count_df["percent"] = (count_df["count"] / total_df) * 100
    fig = px.bar(count_df, x="source", y="percent", color="likert", barmode="group", title="Likert Distribution (%)")
    pio.write_image(fig, os.path.join(OUTPUT_PLOT_DIR, "likert_distribution_global.pdf"))

def compute_correlations(df, a, b):
    df = df.dropna()
    if len(df) < 10:
        return None
    pearson = pearsonr(df[a], df[b])
    spearman = spearmanr(df[a], df[b])
    kendall = kendalltau(df[a], df[b])
    return {
        "pearson_r": pearson[0], "pearson_p": pearson[1],
        "spearman_r": spearman[0], "spearman_p": spearman[1],
        "kendall_tau": kendall[0], "kendall_p": kendall[1],
        "count": len(df)
    }

def main():
    print("🔎 Loading LLM entries...")
    llm_data = load_json_files(os.path.join(RESULTS_ROOT, "templates"), "LLM") + \
               load_json_files(os.path.join(RESULTS_ROOT, "templates-2"), "LLM")
    print(f"✔️ LLM entries loaded: {len(llm_data)}")

    print("🔎 Loading HUMAN scores...")
    human_data = load_json_files(os.path.join(RESULTS_ROOT, "templates"), "HUMAN") + \
                 load_json_files(os.path.join(RESULTS_ROOT, "templates-2"), "HUMAN")
    print(f"✔️ HUMAN entries loaded: {len(human_data)}")

    print("🔎 Loading SCALABRINO scores...")
    scalabrino_data = load_scalabrino()
    print(f"✔️ SCALABRINO entries loaded: {len(scalabrino_data)}")

    all_data = llm_data + human_data + scalabrino_data
    df = pd.DataFrame(all_data)
    df.to_csv(os.path.join(OUTPUT_CSV_DIR, "all_readability_scores.csv"), index=False)

    # === STATISTIQUES GLOBALES ===
    df.groupby("source")["score"].agg(["mean", "std", "count"]).to_csv(
        os.path.join(OUTPUT_CSV_DIR, "score_comparison_by_source.csv"))
    df.groupby("model")["score"].agg(["mean", "std", "count"]).to_csv(
        os.path.join(OUTPUT_CSV_DIR, "score_comparison_by_model.csv"))
    df.groupby("code_type")["score"].agg(["mean", "std", "count"]).to_csv(
        os.path.join(OUTPUT_CSV_DIR, "score_comparison_by_code_type.csv"))

    # === GRAPHIQUES ===
    plot_boxplot(df[df["language"] == "java"], "code_type", "boxplot_by_code_type.pdf", "Score by Code Type (Java only)")
    plot_boxplot(df, "model", "boxplot_by_model.pdf", "Score by Model")
    plot_likert_distribution(df)

    # === CORRÉLATIONS SUR JAVA UNIQUEMENT ===
    print("📊 Computing correlations...")
    df_java = df[df["language"] == "java"]
    pivot = df_java.pivot_table(index="snippet_id", columns="source", values="score", aggfunc="first")
    results = []
    for a, b in [("LLM", "HUMAN"), ("LLM", "SCALABRINO"), ("HUMAN", "SCALABRINO")]:
        if a in pivot.columns and b in pivot.columns:
            corr = compute_correlations(pivot[[a, b]].dropna(), a, b)
            if corr:
                results.append({"A": a, "B": b, **corr})
    pd.DataFrame(results).to_csv(os.path.join(OUTPUT_CSV_DIR, "correlations_java.csv"), index=False)

    # === CORRÉLATIONS AUTRES LANGUAGES (LLM vs HUMAN) ===
    for lang in ["python", "cuda"]:
        df_lang = df[df["language"] == lang]
        pivot = df_lang.pivot_table(index="snippet_id", columns="source", values="score", aggfunc="first")
        if "LLM" in pivot.columns and "HUMAN" in pivot.columns:
            corr = compute_correlations(pivot[["LLM", "HUMAN"]].dropna(), "LLM", "HUMAN")
            if corr:
                out = pd.DataFrame([{"language": lang, **corr}])
                out.to_csv(os.path.join(OUTPUT_CSV_DIR, f"correlations_{lang}.csv"), index=False)

    print("✅ All done!")

if __name__ == "__main__":
    main()
