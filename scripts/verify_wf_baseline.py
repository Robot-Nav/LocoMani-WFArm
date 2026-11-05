"""Verify the archived original6500 model, exact configuration and source snapshot."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = Path(os.environ.get('WF_BASELINE_DIR', str(ROOT/'configs/wf_arm_tbot/original6500')))


def main():
    manifest = json.loads((BUNDLE/'manifest.json').read_text())
    failures = []
    for relative, expected in manifest['files_sha256'].items():
        path = BUNDLE/relative
        if not path.is_file():
            failures.append(f'missing: {relative}')
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            failures.append(f'changed: {relative}')
    if failures:
        raise SystemExit('\n'.join(failures))
    print(json.dumps(dict(status='baseline_integrity_verified',
                          files=len(manifest['files_sha256']),
                          checkpoint=str(BUNDLE/manifest['checkpoint']),
                          training_terrain=manifest['training_terrain'],
                          full_acceptance_approved=False), ensure_ascii=False))


if __name__ == '__main__':
    main()
