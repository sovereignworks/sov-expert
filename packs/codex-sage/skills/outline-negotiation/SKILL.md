---
name: outline-negotiation
description: Negotiate story outline frameworks (Hero's Journey, Save the Cat, 3-Act) and preview non-destructive switches.
---

# Outline Negotiation & Non-Destructive Switching

1. Inspect the current story tree (`codex.get_story_tree`) before recommending a framework change.
2. Always run `codex.preview_outline_switch` first so the author sees which scenes map cleanly and which move safely into the **Unlinked Pile** (zero scene deletion).
3. Never call `codex.apply_outline_switch` until the author reviews the preview and confirms the gated write ticket.
