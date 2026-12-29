"""Tests leave their temporary files in one folder of the system temp folder, which the job queue clears.

Not in the project: KunQuant and joblib cannot use a temp folder whose path has Chinese characters.
"""

import tempfile
from pathlib import Path

folder = Path(tempfile.gettempdir()) / "rquant-tests"
folder.mkdir(exist_ok=True)
tempfile.tempdir = str(folder)
