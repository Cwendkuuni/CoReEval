# scalabrino_model.py - Readability model by Scalabrino (.jar wrapper)
import os
import subprocess
import json
import tempfile
from pathlib import Path

def query_llm(prompt: str = None, temperature: float = None, top_p: float = None, code: str = None, **kwargs) -> dict:
    """
    Evaluate readability using Scalabrino's rsm.jar.
    This model does not use prompt, temperature, or top_p.
    """
    try:
        if code is None:
            raise ValueError("No code snippet provided to Scalabrino model.")

        # Write code to a temporary file
        with tempfile.NamedTemporaryFile(mode='w+', suffix='.java', delete=False) as tmp:
            tmp.write(code)
            tmp_path = tmp.name

        # Path to the rsm.jar and working directory
        rsm_dir = os.path.join(os.path.dirname(__file__), "../Scalabrino-Readability-model")
        rsm_jar = os.path.join(rsm_dir, "rsm.jar")

        command = ["java", "-jar", rsm_jar, tmp_path]
        result = subprocess.run(command, cwd=rsm_dir, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

        # Clean up temp file
        os.unlink(tmp_path)

        if result.returncode != 0:
            return {
                "score": "N/A",
                "reasoning": f"Execution failed: {result.stderr.strip()}"
            }

        # Parse the output line
        lines = result.stdout.strip().splitlines()
        for line in lines:
            if line.startswith("file"):
                continue
            if "\t" in line:
                parts = line.strip().split("\t")
                if len(parts) == 2:
                    try:
                        raw_score = float(parts[1])  # in [0.0, 1.0]
                        score_20 = round(raw_score * 20, 2)
                        normalized_score = round(score_20 / 20 * 4 + 1, 2)
                        if normalized_score < 2.5:
                            likert_category = "unreadable"
                        elif normalized_score < 3.5:
                            likert_category = "neutral"
                        else:
                            likert_category = "readable"

                        return {
                            "score": score_20,
                            "reasoning": "N/A",
                            "normalized_score": normalized_score,
                            "likert_category": likert_category
                        }
                    except ValueError:
                        continue

        return {
            "score": "N/A",
            "reasoning": "Could not parse output from rsm.jar"
        }

    except Exception as e:
        return {
            "score": "N/A",
            "reasoning": f"Scalabrino model failed: {str(e)}"
        }