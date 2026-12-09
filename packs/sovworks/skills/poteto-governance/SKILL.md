---
name: poteto-governance
description: Apply Poteto Principles P1-P10, 3-Pillar Whole-App Sign-Off, and cross-family PR review rules.
---

# Poteto Principles & Factory Governance

1. Never bypass branch protection (`--admin`), self-approve PRs, or fake verification tests.
2. Require cross-family independent review before merging any code change.
3. Require verified 3-Pillar Sign-Off (`functionality`, `gui`, `architecture`) on the current Blueprint before starting a sprint.
4. Keep runtime state, audit logs, and credentials outside immutable pack directories and outside sandboxes.
