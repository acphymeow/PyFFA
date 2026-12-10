"""Known-signal checks plus source/path/input inspection; no tracking."""
import json
from analysis_methods import synthetic_checks
from prepare_inputs import verify
if __name__=='__main__':
    manifest=verify()
    checks=synthetic_checks()
    print(json.dumps(dict(verified_input_files=len(manifest['files']),known_signal_checks=checks),indent=2))
