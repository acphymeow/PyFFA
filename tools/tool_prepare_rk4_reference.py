"""Extract the pinned pre-refactor RK4 reference for independent validation.

Requires the Git history containing ad6a853. Run once from the project root.
An existing reference directory is never overwritten.
"""
import io
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
COMMIT = 'ad6a8532cfe0c0e8b1ba60a817a444bc42612e51'
DESTINATION = ROOT/'benchmarks/rk4_full_20261210/reference'
if DESTINATION.exists():
    raise FileExistsError(DESTINATION)
repository = subprocess.check_output(['git', 'rev-parse', '--show-toplevel'], cwd=ROOT, text=True).strip()
archive = subprocess.check_output(['git', 'archive', COMMIT, 'src', 'examples'], cwd=repository)
DESTINATION.mkdir(parents=True)
tarfile.open(fileobj=io.BytesIO(archive)).extractall(DESTINATION, filter='data')
print('Pinned reference:', COMMIT)
print('Extracted to:', DESTINATION)
