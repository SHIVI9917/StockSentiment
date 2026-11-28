"""Rebuild everything from the raw data:  python run_all.py   (needs git and internet)."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent
for script in ["download_data", "train_sentiment", "process_news", "event_study", "alerts", "export_web"]:
    print(f"\n=== {script} ===", flush=True)
    subprocess.run([sys.executable, f"{script}.py"], cwd=ROOT / "src", check=True)
subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], cwd=ROOT, check=True)
print("\nDone. Start the dashboard with:  streamlit run app.py")
