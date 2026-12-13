import subprocess
import sys

from src.config import DATASETS

SCRIPTS = ["run_stationarity.py", "run_isotropy_fourier.py",
           "run_validation.py", "run_visualization.py"]

for name in DATASETS:
    for script in SCRIPTS:
        print(f"\n##### {script} on {name}")
        subprocess.run([sys.executable, script, name], check=True)