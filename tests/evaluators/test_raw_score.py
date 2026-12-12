"""Tests for raw score functionality in judge utilities."""

from llm_eval_suite.evaluators.judge_utils import parse_judge_reply


def test_parse_judge_reply_json_raw_score():
    """Test that raw scores are stored in details for JSON format."""
    details = {}
    result = parse_judge_reply('{"score": 12, "reason": "good"}', details=details)
    assert result == (1.0, "good")  # 12/10 = 1.2, clamped to 1.0
    assert details["raw_score"] == 12.0


def test_parse_judge_reply_text_raw_score():
    """Test that raw scores are stored in details for text format."""
    details = {}
    result = parse_judge_reply("Score: 12\nReason: good", details=details)
    assert result == (1.0, "good")  # 12/10 = 1.2, clamped to 1.0
    assert details["raw_score"] == 12.0


def test_parse_judge_reply_no_score():
    """Test that details remains empty when no score is found."""
    details = {}
    result = parse_judge_reply("No score here", details=details)
    assert result is None
    assert details == {}


def test_parse_judge_reply_no_details():
    """Test that parse_judge_reply works normally without details parameter."""
    result = parse_judge_reply('{"score": 12, "reason": "good"}')
    assert result == (1.0, "good")  # 12/10 = 1.2, clamped to 1.0
