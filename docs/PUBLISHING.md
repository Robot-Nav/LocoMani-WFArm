# GitHub private publication / 私有仓库发布

[中文 README](../README_CN.md) · [English README](../README.md)

## Repository metadata

- Name: `LocoMani-WFArm`
- Visibility: **private**
- English description: Wheel-legged mobile manipulation with Isaac Lab and MuJoCo: PPO training, workspace learning, and whole-body policy evaluation.
- 中文简介：基于 Isaac Lab 与 MuJoCo 的四轮足移动操作训练框架，包含 PPO 联合控制、机械臂工作空间学习及跨仿真策略评估。
- Topics: `robotics`, `reinforcement-learning`, `isaac-lab`, `mujoco`, `ppo`, `mobile-manipulation`, `wheel-legged-robot`, `pytorch`

## Prepare the exact upload contents

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_wf_acceptance.py tests/test_release.py
python scripts/prepare_release.py
python scripts/publish_github.py
```

The builder creates `.release/LocoMani-WFArm/`, `.release/LocoMani-WFArm.tar.gz`, and `.release/release-manifest.json`. The manifest lists every selected file and its SHA-256 digest. The archive contains the same source snapshot without Git history.

The allowlist lives in `scripts/prepare_release.py`. It selects source files and curated documentation, rejects symlinks, scans for credential signatures, rejects private model/media/checkpoint formats and machine-specific home paths, parses Python syntax, and checks local Markdown links. These checks supplement the explicit file boundary; they cannot identify every possible confidential business detail in arbitrary text.

Original robot assets and local experiment outputs stay on disk and are never copied into the snapshot. Rebuilding replaces only the generated snapshot under `.release/`.

## Authenticate without saving a token

Use a connected GitHub integration when available, or run the publisher from a terminal. It can read `GH_TOKEN` / `GITHUB_TOKEN`, an existing Git credential helper, or a hidden interactive prompt. Do not put credentials in a README, remote URL, shell history, committed `.env`, or script source. Revoke a token that has been disclosed in a chat or log.

To check the selected account without changing a repository:

```bash
python scripts/publish_github.py --auth-check
```

The publisher only connects to the official GitHub API. It does not save the token. Error output contains only a redacted error message, never full response bodies or authorization headers.

## Create or replace the private repository

After checking the snapshot:

```bash
python scripts/publish_github.py --publish
```

The script identifies the authenticated user's account and uses the repository name above. It creates a missing repository as private, or sets an existing same-name repository to private before uploading source blobs. It then commits a complete replacement of the default-branch tree. Files absent from the audited snapshot are removed from that branch's current contents. The update is an ordinary commit with a parent; it does not force-push or delete the repository.

The final check compares all uploaded paths and Git blob IDs with the remote tree, verifies the default-branch commit and private visibility, then writes `.release/publication-result.json` locally. Branch protection or missing repository permissions may prevent publication and must be resolved on the account side. A newer default-branch commit appearing during publication causes the non-forced ref update to fail rather than discard concurrent work.

Existing Git history, other branches, tags, releases and LFS objects are retained. If a previous repository already contained private assets or credentials, removing them from the latest tree does not remove them from history. History cleanup is a separate operation. The script only uploads the new audited source tree.

GitHub API behavior is documented in [repository management](https://docs.github.com/en/rest/repos/repos) and [Git tree creation](https://docs.github.com/en/rest/git/trees). Omitting `base_tree` creates a tree containing only the selected entries, which is how obsolete default-branch files are removed.

The source snapshot contains no GitHub Actions workflow. Repository publication uses the existing repository permission scope without requesting additional workflow permissions. Source checks remain available as local commands.
