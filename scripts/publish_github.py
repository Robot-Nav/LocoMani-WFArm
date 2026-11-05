"""Publish an audited source snapshot as one commit in a private GitHub repository.

Credentials are read from the process environment or a hidden prompt. Existing
default-branch contents are replaced in one ordinary commit; history is preserved.
"""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import getpass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from prepare_release import ROOT, PRIVATE_PARTS, PRIVATE_SUFFIXES, SECRET_PATTERNS, audit_tree

DESCRIPTION = ('Wheel-legged mobile manipulation with Isaac Lab and MuJoCo: '
               'PPO training, workspace learning, and whole-body policy evaluation.')
TOPICS = ['reinforcement-learning', 'robotics', 'isaac-lab', 'mujoco',
          'ppo', 'mobile-manipulation', 'wheel-legged-robot', 'pytorch']


class GitHub:
    def __init__(self, token):
        self.token = token
        self.oauth_scopes = None

    def call(self, method, path, payload=None, missing_ok=False):
        request = Request('https://api.github.com' + path, method=method,
                          data=json.dumps(payload).encode() if payload is not None else None,
                          headers={'Authorization': 'Bearer ' + self.token,
                                   'Accept': 'application/vnd.github+json',
                                   'User-Agent': 'LocoMani-WFArm-source-publisher',
                                   'X-GitHub-Api-Version': '2022-11-28',
                                   'Content-Type': 'application/json'})
        try:
            with urlopen(request, timeout=45) as response:
                self.oauth_scopes = response.headers.get('X-OAuth-Scopes')
                body = response.read()
                return json.loads(body) if body else None
        except HTTPError as error:
            if missing_ok and error.code == 404:
                return None
            # Only report the error message, never full bodies or authorization headers.
            try:
                message = str(json.loads(error.read()).get('message', ''))[:600]
            except (ValueError, OSError):
                message = ''
            message = message.replace(self.token, '[redacted]')
            for pattern in SECRET_PATTERNS:
                message = pattern.sub('[redacted]', message)
            raise RuntimeError(f'GitHub {method} {path}: HTTP {error.code} {message}') from None


def read_token(stdin=False):
    if stdin:
        token = sys.stdin.readline().strip()
    else:
        token = os.environ.get('GH_TOKEN') or os.environ.get('GITHUB_TOKEN')
        if not token:
            probe = subprocess.run(['git', 'config', '--get', 'credential.helper'], capture_output=True, text=True)
            if probe.returncode == 0 and probe.stdout.strip():
                credential = subprocess.run(['git', 'credential', 'fill'],
                    input='protocol=https\nhost=github.com\n\n', capture_output=True, text=True,
                    env={**os.environ, 'GIT_TERMINAL_PROMPT': '0'})
                for line in credential.stdout.splitlines():
                    if line.startswith('password='):
                        token = line.partition('=')[2]
            if not token:
                token = getpass.getpass('GitHub token (hidden, not saved): ')
    if not token:
        raise ValueError('No GitHub authentication provided')
    return token


def publish(api, snapshot, name):
    files = audit_tree(snapshot)
    data = {p: (snapshot / p).read_bytes() for p in files}
    user = api.call('GET', '/user')
    owner = user['login']
    repo_path = f'/repos/{owner}/{name}'
    repo = api.call('GET', repo_path, missing_ok=True)
    if repo is None:
        repo = api.call('POST', '/user/repos', {
            'name': name, 'private': True, 'description': DESCRIPTION,
            'auto_init': True, 'has_wiki': False,
        })
    else:
        # Make visibility private before uploading even one source blob.
        repo = api.call('PATCH', repo_path, {'private': True, 'description': DESCRIPTION})
    if not repo.get('private') or not api.call('GET', repo_path).get('private'):
        raise RuntimeError('Repository privacy verification failed')
    print(f"Verified private repository: {repo['html_url']}", flush=True)
    branch = repo['default_branch']
    ref = api.call('GET', repo_path + '/git/ref/heads/' + branch, missing_ok=True)
    # An existing empty repo needs its initial ref before Git database operations.
    if ref is None:
        readme = data[Path('README.md')]
        api.call('PUT', repo_path + '/contents/README.md', {
            'message': 'Initialize private source repository', 'branch': branch,
            'content': base64.b64encode(readme).decode(),
        })
        ref = api.call('GET', repo_path + '/git/ref/heads/' + branch)
    parent = ref['object']['sha']
    previous = api.call('GET', repo_path + '/git/trees/' + parent + '?recursive=1')
    previous_private_paths = [entry['path'] for entry in previous['tree']
        if entry['type'] == 'blob' and
        (set(Path(entry['path']).parts) & PRIVATE_PARTS or Path(entry['path']).suffix.lower() in PRIVATE_SUFFIXES)]

    def upload(item):
        relative, content = item
        result = api.call('POST', repo_path + '/git/blobs', {
            'content': base64.b64encode(content).decode(), 'encoding': 'base64',
        })
        return {'path': relative.as_posix(), 'mode': '100755' if relative.suffix == '.sh' else '100644',
                'type': 'blob', 'sha': result['sha']}

    with ThreadPoolExecutor(max_workers=3) as pool:
        entries = []
        for entry in pool.map(upload, data.items()):
            entries.append(entry)
            if len(entries) % 50 == 0 or len(entries) == len(data):
                print(f'Uploaded source files: {len(entries)}/{len(data)}', flush=True)
    # Omitting base_tree builds the entire new tree and removes obsolete files.
    tree = api.call('POST', repo_path + '/git/trees', {'tree': entries})
    commit = api.call('POST', repo_path + '/git/commits', {
        'message': 'Publish training sources and bilingual project documentation',
        'tree': tree['sha'], 'parents': [parent],
    })
    api.call('PATCH', repo_path + '/git/refs/heads/' + branch,
             {'sha': commit['sha'], 'force': False})
    remote = api.call('GET', repo_path + '/git/trees/' + tree['sha'] + '?recursive=1')
    expected = {entry['path']: entry['sha'] for entry in entries}
    actual = {entry['path']: entry['sha'] for entry in remote['tree'] if entry['type'] == 'blob'}
    if remote.get('truncated') or expected != actual:
        raise RuntimeError('Remote tree verification failed')
    final_ref = api.call('GET', repo_path + '/git/ref/heads/' + branch)
    if final_ref['object']['sha'] != commit['sha'] or not api.call('GET', repo_path).get('private'):
        raise RuntimeError('Remote commit or privacy changed during publication')
    try:
        api.call('PUT', repo_path + '/topics', {'names': TOPICS})
    except RuntimeError:
        print('Source published; repository topics could not be updated.')
    report = {'url': repo['html_url'], 'private': True, 'branch': branch,
              'commit': commit['sha'], 'file_count': len(entries),
              'tree_verified': True,
              'previous_tree_private_path_count': len(previous_private_paths),
              'previous_history_preserved': True,
              'local_sha256': {p.as_posix(): hashlib.sha256(content).hexdigest() for p, content in data.items()}}
    (ROOT / '.release').mkdir(exist_ok=True)
    (ROOT / '.release' / 'publication-result.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'local_sha256'}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, default=ROOT / '.release' / ROOT.name)
    parser.add_argument('--repo-name', default=ROOT.name)
    parser.add_argument('--publish', action='store_true', help='Create/update the private repository')
    parser.add_argument('--auth-check', action='store_true', help='Read account identity without writing to GitHub')
    parser.add_argument('--token-stdin', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.repo_name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-' for c in args.repo_name):
        parser.error('Invalid GitHub repository name')
    if args.auth_check:
        api = GitHub(read_token(args.token_stdin))
        user = api.call('GET', '/user')
        print(json.dumps({'authenticated': True, 'login': user['login'], 'oauth_scopes': api.oauth_scopes}))
    elif args.publish:
        # Complete the local audit before asking for or using credentials.
        audit_tree(args.snapshot)
        publish(GitHub(read_token(args.token_stdin)), args.snapshot, args.repo_name)
    else:
        count = len(audit_tree(args.snapshot))
        print(json.dumps({'action': 'plan', 'repository': args.repo_name, 'private': True,
                          'file_count': count, 'description': DESCRIPTION,
                          'update': 'Replace the default-branch tree; preserve commit history.'}))


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, ValueError, OSError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1)
