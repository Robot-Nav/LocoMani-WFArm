"""Build a source-only GitHub snapshot and reject private assets or credentials."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import shutil
import tarfile

ROOT = Path(__file__).resolve().parents[1]
TOP_FILES = {
    'README.md', 'README_CN.md', 'PROJECT_ANALYSIS_CN.md', 'PROJECT_INTRO.md',
    'LICENSE', 'NOTICE', 'CONTRIBUTING.md', 'CODE_OF_CONDUCT.md', 'CITATION.cff',
    '.gitignore', '.gitattributes', '.pre-commit-config.yaml', 'pyproject.toml',
    'requirements.txt', 'requirements-dev.txt', 'requirements-td3.txt', 'project_identity.json',
}
DOC_FILES = {
    'docs/README.md', 'docs/INSTALLATION.md', 'docs/ASSETS.md', 'docs/PUBLISHING.md',
    'docs/ENV_DETAILS.md', 'docs/ENV_DETAILS_CN.md', 'docs/WBC_MIXED_FRAME.md',
    'docs/WBC_MIXED_FRAME_CN.md', 'docs/WF_ARM_TBOT_CN.md', 'docs/WF_ARM_WORKSPACE_CN.md',
    'docs/WF_TRAINING_SEQUENCE_CN.md', 'docs/PROJECT_RENAME_CN.md', 'configs/README.md',
    'experiments/rough/README.md', 'experiments/rough/WORKSPACE90.md',
    'experiments/workspace90/README.md', 'experiments/duet_wbc/README.md',
    'experiments/duet_wbc/IMPLEMENTATION_STATUS.md', '.github/LICENSE_HEADER.txt',
}
OMITTED_SCRIPTS = {
    'organize_wf_artifacts.py', 'organize_wf_workspace.py', 'prune_inactive_wf_logs.py',
    'record_wf_collision_presentation.py', 'record_wf_presentation.py', 'record_wf_rough.py',
    'render_wf_workspace_demo.py', 'audit_wf_mild_pilot.py',
}
# These launchers encode historical run identities; the finite train entry points are retained.
OMITTED_EXPERIMENTS = {
    'experiments/rough/launch_workspace90.py', 'experiments/rough/supervise.py',
    'experiments/workspace90/defer.py',
}
TEXT_SUFFIXES = {'.py', '.md', '.txt', '.toml', '.yaml', '.yml', '.json', '.sh', '.cfg', '.cff'}
PRIVATE_SUFFIXES = {
    '.urdf', '.xacro', '.srdf', '.sdf', '.world', '.xml', '.usd', '.usda', '.usdc', '.usdz',
    '.stl', '.dae', '.obj', '.mtl', '.mesh', '.step', '.stp', '.glb', '.gltf', '.bin',
    '.pt', '.pth', '.ckpt', '.onnx', '.jit', '.safetensors', '.npy', '.npz', '.pkl', '.hdf5',
    '.mp4', '.mov', '.avi', '.gif', '.png', '.jpg', '.jpeg', '.pdf', '.docx', '.pptx',
}
PRIVATE_PARTS = {
    'wf-arm-tbot', 'robots', 'logs', 'outputs', 'data', 'source_snapshot', 'provenance',
    '.aws', '.agents', '.codex', '.git', '__pycache__', '.isaaclab_cache', '.release',
}
SECRET_PATTERNS = [
    re.compile(r'\bgh[pousr]_[A-Za-z0-9]{20,}\b'),
    re.compile(r'\bgithub_pat_[A-Za-z0-9_]{20,}\b'),
    re.compile(r'\bAKIA[A-Z0-9]{16}\b'),
    re.compile(r'\bsk-[A-Za-z0-9_-]{24,}\b'),
    re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----'),
    re.compile(r'https?://[^\s/@]+:[^\s/@]+@'),
    re.compile(r'(?im)^\s*(?:export\s+)?(?:GH_TOKEN|GITHUB_TOKEN|AWS_SECRET_ACCESS_KEY)\s*=\s*[\x22\x27]?[A-Za-z0-9_/+\-]{16,}'),
]


def selected_files(root=ROOT):
    selected = {Path(p) for p in TOP_FILES | DOC_FILES}
    for folder, suffixes in [
        ('source', {'.py', '.toml', '.yaml'}), ('scripts', {'.py'}),
        ('tests', {'.py'}), ('experiments', {'.py'}), ('mujoco/deploy/deploy_mujoco', {'.py', '.yaml', '.txt'}),
    ]:
        for path in (root / folder).rglob('*'):
            relative = path.relative_to(root)
            if path.is_file() and path.suffix in suffixes and not (set(relative.parts) & PRIVATE_PARTS):
                if folder == 'scripts' and path.name in OMITTED_SCRIPTS:
                    continue
                if relative.as_posix() in OMITTED_EXPERIMENTS:
                    continue
                selected.add(relative)
    selected.add(Path('experiments/rough/run_workspace90.sh'))
    return sorted(selected)


def validate_file(relative, data):
    path = Path(relative)
    if set(path.parts) & PRIVATE_PARTS or path.suffix.lower() in PRIVATE_SUFFIXES:
        raise ValueError(f'Private asset or output selected: {relative}')
    if path.suffix not in TEXT_SUFFIXES and path.name not in TOP_FILES:
        raise ValueError(f'Unsupported file type: {relative}')
    if len(data) > 1_000_000:
        raise ValueError(f'Unexpectedly large source file: {relative}')
    source = data.decode('utf-8')
    for pattern in SECRET_PATTERNS:
        if pattern.search(source):
            # Never include the matching value in an error or report.
            raise ValueError(f'Possible credential in {relative}; value redacted')
    if re.search(r'/' + r'home/[^/\s]+/', source):
        raise ValueError(f'Machine-specific home path in {relative}')
    if path.suffix == '.py':
        ast.parse(source, filename=str(relative))


def audit_tree(directory):
    root = Path(directory).resolve()
    actual = set()
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError(f'Symlinks are not allowed: {path.relative_to(root)}')
        if path.is_file():
            relative = path.relative_to(root)
            validate_file(relative, path.read_bytes())
            actual.add(relative)
    expected = set(selected_files(root))
    if actual != expected:
        raise ValueError(f'Snapshot differs from the release allowlist: {sorted(str(p) for p in actual ^ expected)}')
    # Check local Markdown destinations, including code-file links. Hash fragments are optional.
    for relative in actual:
        if relative.suffix != '.md':
            continue
        content = (root / relative).read_text()
        for target in re.findall(r'\]\(([^\s)]+)\)', content):
            if re.match(r'(?:https?://|mailto:|#)', target):
                continue
            destination = target.split('#', 1)[0]
            candidate = (root / relative.parent / destination).resolve()
            if not candidate.is_relative_to(root) or not candidate.exists():
                raise ValueError(f'Broken or external local link in {relative}: {target}')
    return sorted(actual)


def build(output):
    output = Path(output).resolve()
    # Only replace generated snapshots under .release; never touch a source checkout.
    if not output.is_relative_to(ROOT / '.release') or output == ROOT / '.release':
        raise ValueError('Output must be a subdirectory of .release/')
    files = selected_files()
    payload = {}
    for relative in files:
        path = ROOT / relative
        if path.is_symlink() or not path.is_file():
            raise ValueError(f'Missing source file or symlink selected: {relative}')
        data = path.read_bytes()
        validate_file(relative, data)
        payload[relative] = data
    if output.exists():
        shutil.rmtree(output)
    for relative, data in payload.items():
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    audit_tree(output)
    manifest = {p.as_posix(): hashlib.sha256(data).hexdigest() for p, data in payload.items()}
    report = {'repository': ROOT.name, 'visibility': 'private', 'file_count': len(manifest),
              'total_bytes': sum(map(len, payload.values())), 'sha256': manifest}
    report_path = output.parent / 'release-manifest.json'
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    archive = output.parent / (output.name + '.tar.gz')
    with tarfile.open(archive, 'w:gz') as bundle:
        for relative in files:
            bundle.add(output / relative, arcname=str(Path(output.name) / relative), recursive=False)
    print(json.dumps({k: v for k, v in report.items() if k != 'sha256'}, ensure_ascii=False))
    print(f'Snapshot: {output}\nArchive: {archive}\nManifest: {report_path}')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / '.release' / ROOT.name)
    parser.add_argument('--check', type=Path, help='Audit an existing snapshot without writing')
    args = parser.parse_args()
    if args.check:
        print(f'Audited {len(audit_tree(args.check))} source files')
    else:
        build(args.output)


if __name__ == '__main__':
    main()
