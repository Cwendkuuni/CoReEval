# run_rq3_all.py

import subprocess
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)

RQ3_SCRIPTS = [
    "stats/rq3_1_score_alignment.py",
    "stats/rq3_2_score_stability.py",
    "stats/rq3_3_aspect_coverage.py"
]

def main():
    logging.info("=== Running all RQ3 analyses ===")
    for script in RQ3_SCRIPTS:
        path = Path(script)
        if not path.exists():
            logging.warning(f"Script not found: {script}")
            continue
        logging.info(f"▶ Executing {script}")
        subprocess.run(["python", str(path)], check=True)
    logging.info("✅ All RQ3 analyses completed.")

if __name__ == "__main__":
    main()

