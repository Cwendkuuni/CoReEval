# run_rq2_all.py

import subprocess
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)

RQ2_SCRIPTS = [
    "stats/rq2_1_persona_impact.py",
    "stats/rq2_2_prompting_impact.py",
    "stats/rq2_3_decoding_impact.py",
    "stats/rq2_4_model_impact.py"
]

def main():
    logging.info("=== Running all RQ2 analyses ===")
    for script in RQ2_SCRIPTS:
        if not Path(script).exists():
            logging.warning(f"Script not found: {script}")
            continue
        logging.info(f"Executing {script}")
        subprocess.run(["python", script], check=True)
    logging.info("All RQ2 analyses completed successfully.")

if __name__ == "__main__":
    main()

