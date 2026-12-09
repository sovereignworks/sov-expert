---
name: sprint-operations
description: Inspect program state, sprint story progress, DBOS jobs, and stage transitions cleanly.
---

# Sprint Operations Playbook

1. Call `sovworks.list_programs` or `sovworks.get_program_state` first to ground every answer in live state.
2. Use `sovworks.get_sprint_status` and `sovworks.get_job` to diagnose paused sprints or running DBOS jobs.
3. Propose `sovworks.generate_pre_sprint_preview`, `sovworks.request_sprint_approval`, or `sovworks.build_after_action` only after verifying prerequisites — all three require explicit human confirmation.
