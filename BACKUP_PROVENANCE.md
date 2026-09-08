# Private source snapshot provenance

Prepared from `/home/jykd/mint-eval` on 2026-09-08, without modifying that
working copy or contacting its upstream remote.

- Upstream: https://github.com/RenMing-Huang/MINT.git
- Original branch: `main`
- Upstream/local base commit: `e839375ca39c09ce9d0fdbabe8d5866497ab24b3`
- Local modifications: `.gitignore` and
  `lerobot_policy_mint/src/lerobot_policy_mint/configuration_mint.py`.
- Authored additions: both evaluation/report scripts and the five markdown
  reports under `reports/` are preserved.
- This is a curated source snapshot, not an upstream-history mirror. There
  are no Git submodule entries in the original indexed tree. Original license
  and source/configuration files are retained.

Recorded dependency declarations remain in `requirements.txt` and
`lerobot_policy_mint/pyproject.toml`: Python >=3.12, `lerobot==0.4.3`,
`scipy>=1.10.1,<1.15`, and Transformers from upstream branch
`fix/lerobot_openpi`. That branch reference is **not an immutable dependency
pin**; no more precise installed Transformers revision was established by this
backup. Supporting local LIBERO checkout was pinned at
`8f1084e3132a39270c3a13ebe37270a43ece2a01` from
https://github.com/Lifelong-Robot-Learning/LIBERO.git.

Generated logs, result JSON, rendered local artifacts, upstream demonstration
videos, environments, model weights, Hugging Face caches, and gated datasets
are intentionally omitted. The upstream documentation site's omitted video
links are not expected to render in this source-only backup. Restore licensed
upstream media/dependencies separately using the recorded upstream revision
when needed; this snapshot is not a bundled runnable model installation.

Destination must be a private user-owned repository. No upstream origin is
configured in this staging repository; no commit, push, or model evaluation
was performed during preparation.
