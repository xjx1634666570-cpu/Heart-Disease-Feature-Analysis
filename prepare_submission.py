"""Execute the official-data notebook and capture real provenance. Run locally."""
import argparse
import hashlib
import json
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from analysis import DATA, SOURCE, API, CODES, download_data

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--retrieved', type=date.fromisoformat, help='Actual acquisition date, YYYY-MM-DD; omit if unknown')
    args = parser.parse_args()
    acquired = args.retrieved.isoformat() if args.retrieved else None
    if not DATA.exists():
        download_data()
        acquired = date.today().isoformat()
    provenance = {
        'source': SOURCE, 'api': API, 'release': '2025',
        'file': str(DATA.relative_to(ROOT)), 'sha256': hashlib.sha256(DATA.read_bytes()).hexdigest(),
        'retrieval_date': acquired, 'recorded_at_utc': datetime.now(timezone.utc).isoformat(),
        'measure_ids': list(CODES), 'prevalence_type': 'AgeAdjPrv',
        'note': 'Hash is for the local input file; retrieval date is user-supplied or recorded on new download.'
    }
    (DATA.parent / 'provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    # Use the same Python environment for execution and dependency capture.
    subprocess.run([sys.executable, '-m', 'jupyter', 'nbconvert', '--to', 'notebook', '--execute', '--inplace', 'analysis.ipynb', '--ExecutePreprocessor.timeout=900', '--ExecutePreprocessor.kernel_name=python3'], cwd=ROOT, check=True)
    with (ROOT / 'environment-lock.txt').open('w', encoding='utf-8') as out:
        subprocess.run([sys.executable, '-m', 'pip', 'freeze'], cwd=ROOT, stdout=out, check=True)
    print('Notebook, data provenance, and environment captured. Review results and personal-contribution statements before submitting.')

if __name__ == '__main__':
    main()
