"""Tests for sov_expert.context shared Context Assembler & scoped recall."""

from __future__ import annotations

from pathlib import Path

from sov_expert.context import assemble_work_context
from sov_expert.state import StateStore


def test_context_assembler_recalls_scene19_character_traits_diagnostics_and_scoped_memory(
    tmp_path: Path,
) -> None:
    store = StateStore(tmp_path / "expert.sqlite")
    try:
        store.add_memory(
            "codex",
            "mara_trait",
            "Mara cannot read; she recognizes the wax seal by touch.",
            tags="character,constraint",
            scope="work:book_a",
        )
        store.add_memory(
            "codex",
            "other_book_secret",
            "Captain Orlov hides a submarine under Lake Erie.",
            tags="character",
            scope="work:book_b",
        )
        sections = [
            {
                "id": f"sec_{i}",
                "position": i,
                "title": f"Scene {i}",
                "beat_goal": f"Objective for scene {i}",
                "timeline_date": "1910" if i == 19 else "1909",
                "pov": "Mara" if i == 19 else "Arthur",
                "location": "Old Depot",
                "prose": (
                    "Mara inspects the Silver Comet express ticket in the fog."
                    if i == 19
                    else f"Draft prose {i}."
                ),
                "swain": {
                    "goal": "Verify seal",
                    "conflict": "Guard arrives",
                    "disaster": "Seal cracked",
                },
            }
            for i in range(1, 21)
        ]
        bundle = {
            "work": {
                "id": "book_a",
                "title": "The Wax Seal",
                "doc_type": "novel",
                "target_words": 80000,
            },
            "lifecycle": {"current_stage": "drafting", "draft_number": 1, "active_checks": []},
            "sections": sections,
            "entries": [
                {
                    "id": "e_old",
                    "entry_type": "character",
                    "name": "Mara",
                    "summary": "OLD SUPERSEDED TRAIT: Mara is a scholar.",
                    "status": "superseded",
                },
                {
                    "id": "e_active",
                    "entry_type": "character",
                    "name": "Mara",
                    "summary": "Mara cannot read. She recognizes the seal by touch.",
                    "status": "active",
                    "canon_tier": "primary",
                },
                {
                    "id": "e_rej",
                    "entry_type": "fact",
                    "name": "Twins Ending",
                    "summary": "Rejected because too predictable.",
                    "status": "rejected",
                },
            ],
            "diagnostics": [
                {
                    "severity": "warning",
                    "code": "anachronism",
                    "message": "'Scene 19' (1910) mentions 'Silver Comet' (1932).",
                }
            ],
        }
        prompt_text = "\n".join(
            assemble_work_context(
                bundle,
                "What must we remember about Mara in scene 19, and is there a historical error?",
                state=store,
                expert_id="codex",
                memory_scopes=("work:book_a",),
            )
        )
        assert "Mara cannot read. She recognizes the seal by touch." in prompt_text
        assert "OLD SUPERSEDED TRAIT" not in prompt_text
        assert "DECIDED AGAINST (REJECTED)" in prompt_text and "Twins Ending" in prompt_text
        assert "Objective for scene 19" in prompt_text
        assert "Silver Comet express ticket" in prompt_text
        assert "'Scene 19' (1910) mentions 'Silver Comet' (1932)." in prompt_text
        assert "recognizes the wax seal by touch" in prompt_text
        # Zero cross-book leakage!
        assert "Captain Orlov" not in prompt_text

        # Exact scene number match: "scene 1" must NOT falsely rank scenes 10/11/12.
        from sov_expert.context import select_relevant_sections

        s1 = select_relevant_sections(sections, "scene 1")
        assert [s["position"] for s in s1] == [1]
        many = [{"position": i, "title": f"Scene {i}"} for i in range(1, 1011)]
        assert [s["position"] for s in select_relevant_sections(many, "scene 100")] == [100]

        # Full Swain, full focused prose, and all diagnostics (>12) are preserved without truncation.
        sections[18]["swain"] = {"goal": "G" * 350, "disaster": "UNIQUE_DISASTER_TAIL"}
        sections[18]["prose"] = ("P" * 1300) + " UNIQUE_PROSE_ENDING"
        bundle["diagnostics"] = [
            {"severity": "warning", "code": "check", "message": f"Diagnostic #{i}"}
            for i in range(1, 16)
        ]
        full_prompt = "\n".join(assemble_work_context(bundle, "Check scene 19"))
        assert "UNIQUE_DISASTER_TAIL" in full_prompt
        assert "UNIQUE_PROSE_ENDING" in full_prompt
        assert "Diagnostic #15" in full_prompt
    finally:
        store.close()
