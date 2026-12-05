"""Unit tests cho Chặng 4A: Chỉ số sư phạm kiểm bằng code, AF tất định 7 mẫu và cross-family judge."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from evaluate_content_fidelity_v2 import check_cross_family_compliance  # noqa: E402
from pedagogical_and_af_metrics import (  # noqa: E402
    compute_pedagogical_code_metrics,
    verify_template_algorithm_fidelity,
)
from seed_reservoir_demo import AFTER_SCRIPT, BEFORE_SCRIPT  # noqa: E402


def test_pedagogical_code_metrics_contrast_before_after():
    before = compute_pedagogical_code_metrics(BEFORE_SCRIPT, max_av_drift_ms=None)
    after = compute_pedagogical_code_metrics(AFTER_SCRIPT, max_av_drift_ms=25.0)

    assert before["has_predict_scene"] is False
    assert before["has_checkpoint"] is False
    assert before["text_only_scene_ratio"] == 1.0
    assert before["conversational_pronoun_ratio"] == 0.0

    assert after["has_predict_scene"] is True
    assert after["has_checkpoint"] is True
    assert after["checkpoint_count"] == 1
    assert after["text_only_scene_ratio"] < before["text_only_scene_ratio"]
    assert after["conversational_pronoun_ratio"] >= 0.8
    assert after["max_av_drift_ms"] == 25.0
    assert after["pedagogical_code_score"] > before["pedagogical_code_score"] + 50.0


def test_verify_template_algorithm_fidelity_all_seven_templates(tmp_path: Path):
    res = verify_template_algorithm_fidelity(work_dir=tmp_path)
    assert res["total_templates"] == 7
    assert res["all_ast_valid"] is True
    assert res["all_checkpoints_exact"] is True
    assert res["mean_af_code"] == 1.0
    assert res["mean_max_av_drift_ms"] <= 120.0
    assert res["mean_sync_av_code"] >= 0.98

    names = {item["template"] for item in res["templates"]}
    assert names == {
        "insertion_sort",
        "merge_sort",
        "selection_sort",
        "bubble_sort",
        "quicksort",
        "reservoir_sampling",
        "mapreduce_flow",
    }


def test_cross_family_judge_compliance():
    bad = check_cross_family_compliance("gemini-2.5-flash", "gemini-2.5-pro")
    assert bad["same_family"] is True
    assert bad["compliant_with_agents_s6"] is False
    assert bad["warning"] is not None

    good_deepseek = check_cross_family_compliance("gemini-2.5-flash", "deepseek-chat")
    assert good_deepseek["same_family"] is False
    assert good_deepseek["compliant_with_agents_s6"] is True
    assert good_deepseek["warning"] is None

    good_openai = check_cross_family_compliance("gemini-2.5-flash", "gpt-4o-mini")
    assert good_openai["same_family"] is False
    assert good_openai["compliant_with_agents_s6"] is True
