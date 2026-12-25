import sys
from pathlib import Path

# `streamlit run src/app.py` puts src/ on the path; do the same here.
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
