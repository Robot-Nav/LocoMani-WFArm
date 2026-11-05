"""Publication boundaries: private assets stay local and remote updates are checked."""

import hashlib
import ast
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import prepare_release as release
import publish_github as publisher


@pytest.mark.parametrize('path', [
    'wf-arm-tbot/config/robot.json', 'mujoco/robots/robot.py',
    'configs/source_snapshot/private.py', 'docs/private.urdf',
    'source/mesh.STL', 'scripts/weights.pt', 'docs/demo.mp4',
])
def test_private_assets_are_rejected_even_if_selected(path):
    with pytest.raises(ValueError, match='Private asset'):
        release.validate_file(Path(path), b'private')


@pytest.mark.parametrize('content', [
    'token=' + 'gh' + 'p_' + 'x' * 36,
    'token=' + 'github' + '_pat_' + 'x' * 50,
    '-----BEGIN ' + 'OPENSSH PRIVATE KEY-----',
    'https://' + 'someone:password@github.com/example/repo',
])
def test_credentials_fail_without_disclosing_values(content):
    with pytest.raises(ValueError) as error:
        release.validate_file(Path('README.md'), content.encode())
    assert 'value redacted' in str(error.value)
    assert content not in str(error.value)


def test_allowlist_excludes_generated_data_snapshots_and_presentations():
    selected = release.selected_files()
    assert Path('scripts/rsl_rl/train.py') in selected
    assert Path('README.md') in selected and Path('README_CN.md') in selected
    assert not any(set(path.parts) & release.PRIVATE_PARTS for path in selected)
    assert not any(path.suffix.lower() in release.PRIVATE_SUFFIXES for path in selected)
    assert not any(path.name.startswith('record_wf_') for path in selected)
    assert Path('experiments/duet_wbc/protected_files.sha256.json') not in selected


def test_snapshot_audit_rejects_extra_files_broken_links_and_symlinks(tmp_path, monkeypatch):
    monkeypatch.setattr(release, 'selected_files', lambda root=None: [Path('README.md')])
    (tmp_path / 'README.md').write_text('Project\n')
    assert release.audit_tree(tmp_path) == [Path('README.md')]
    (tmp_path / 'extra.py').write_text('x = 1\n')
    with pytest.raises(ValueError, match='allowlist'):
        release.audit_tree(tmp_path)
    (tmp_path / 'extra.py').unlink()
    (tmp_path / 'README.md').write_text('[Missing](absent.md)')
    with pytest.raises(ValueError, match='Broken'):
        release.audit_tree(tmp_path)
    (tmp_path / 'README.md').write_text('Project\n')
    (tmp_path / 'linked.py').symlink_to(tmp_path / 'README.md')
    with pytest.raises(ValueError, match='Symlinks'):
        release.audit_tree(tmp_path)


class FakeGitHub:
    def __init__(self, private=True, correct_tree=True):
        self.private = private
        self.correct_tree = correct_tree
        self.calls = []
        self.entries = []
        self.ref = 'parent-commit'

    def call(self, method, path, payload=None, missing_ok=False):
        self.calls.append((method, path, payload))
        if path == '/user':
            return {'login': 'example'}
        base = '/repos/example/LocoMani-WFArm'
        if path == base:
            return {'private': self.private, 'default_branch': 'main',
                    'html_url': 'https://github.com/example/LocoMani-WFArm'}
        if '/git/ref/heads/' in path:
            return {'object': {'sha': self.ref}}
        if path.endswith('/git/blobs'):
            # Git uses a SHA-1 blob hash; only stable IDs matter to this mock.
            return {'sha': hashlib.sha256(payload['content'].encode()).hexdigest()}
        if path.endswith('/git/trees'):
            self.entries = payload['tree']
            return {'sha': 'new-tree'}
        if path.endswith('/git/commits'):
            return {'sha': 'new-commit'}
        if '/git/refs/heads/' in path:
            self.ref = payload['sha']
            return {}
        if '/git/trees/' in path:
            return {'truncated': False, 'tree': self.entries if self.correct_tree else []}
        if path.endswith('/topics'):
            return {}
        raise AssertionError((method, path))


def setup_publication(tmp_path, monkeypatch):
    snapshot = tmp_path / 'snapshot'
    snapshot.mkdir()
    (snapshot / 'README.md').write_text('Source only\n')
    monkeypatch.setattr(publisher, 'ROOT', tmp_path)
    monkeypatch.setattr(publisher, 'audit_tree', lambda path: [Path('README.md')])
    return snapshot


def test_publisher_confirms_private_before_upload_and_replaces_tree_without_force(tmp_path, monkeypatch):
    snapshot = setup_publication(tmp_path, monkeypatch)
    api = FakeGitHub()
    publisher.publish(api, snapshot, 'LocoMani-WFArm')
    methods = [(method, path) for method, path, _ in api.calls]
    privacy_update = methods.index(('PATCH', '/repos/example/LocoMani-WFArm'))
    first_upload = methods.index(('POST', '/repos/example/LocoMani-WFArm/git/blobs'))
    assert privacy_update < first_upload
    tree = next(payload for _, path, payload in api.calls if path.endswith('/git/trees'))
    assert 'base_tree' not in tree and [item['path'] for item in tree['tree']] == ['README.md']
    commit = next(payload for _, path, payload in api.calls if path.endswith('/git/commits'))
    assert commit['parents'] == ['parent-commit']
    update = next(payload for _, path, payload in api.calls if '/git/refs/' in path)
    assert update['force'] is False
    assert (tmp_path / '.release/publication-result.json').exists()


def test_publisher_uploads_nothing_if_privacy_verification_fails(tmp_path, monkeypatch):
    snapshot = setup_publication(tmp_path, monkeypatch)
    api = FakeGitHub(private=False)
    with pytest.raises(RuntimeError, match='privacy'):
        publisher.publish(api, snapshot, 'LocoMani-WFArm')
    assert not any(path.endswith('/git/blobs') for _, path, _ in api.calls)


def test_publisher_rejects_remote_content_mismatch(tmp_path, monkeypatch):
    snapshot = setup_publication(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match='tree verification'):
        publisher.publish(FakeGitHub(correct_tree=False), snapshot, 'LocoMani-WFArm')
    assert not (tmp_path / '.release/publication-result.json').exists()


def test_geometry_defaults_derive_fk_and_wheel_radius_from_external_model(tmp_path):
    # Extract the pure function without importing the simulator package or private assets.
    source = release.ROOT / 'source/LocoMani-WFArm/LeggedManip_Lab/assets/wf_arm_tbot/robot_spec.py'
    node = next(node for node in ast.parse(source.read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name == 'asset_geometry_defaults')
    namespace = {'ET': ET, 'math': math}
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<geometry defaults>', 'exec'), namespace)
    model = tmp_path / 'synthetic.urdf'
    model.write_text('''<robot name="synthetic">
      <link name="base"/><link name="arm"/><link name="tip"/>
      <link name="wheel"><collision><geometry><cylinder radius="0.2" length="0.1"/></geometry></collision></link>
      <joint name="shoulder" type="revolute"><parent link="base"/><child link="arm"/>
        <origin xyz="1 0 0"/><axis xyz="0 0 1"/></joint>
      <joint name="tool" type="fixed"><parent link="arm"/><child link="tip"/><origin xyz="1 0 0"/></joint>
      </robot>''')
    derive = namespace['asset_geometry_defaults']
    position, quaternion, radius = derive(model, 'base', 'tip', {'shoulder': math.pi/2}, (0., 0., 0.), ['wheel'])
    assert position == pytest.approx((1., 1., 0.))
    assert quaternion == pytest.approx((math.sqrt(.5), 0., 0., math.sqrt(.5)))
    assert radius == .2
    with pytest.raises(ValueError, match='disconnected'):
        derive(model, 'missing', 'tip', {'shoulder': 0.}, (0., 0., 0.), ['wheel'])
