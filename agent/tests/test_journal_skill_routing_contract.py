"""Journal routing contract: one route per request kind (issue #2568)."""

from __future__ import annotations

import pytest

from src.agent.tools import ToolRegistry
from src.config.accessor import get_env_config
from src.product.context import ContextBuilder
from src.product.resources.memory import WorkspaceMemory
from src.product.resources.skills import SkillsLoader
from src.product.tool_policy import ToolPolicy

pytestmark = pytest.mark.unit


def _prompt() -> str:
    return ContextBuilder(
        ToolRegistry(policy=ToolPolicy.from_config(get_env_config())), WorkspaceMemory()
    ).build_system_prompt()


def _routing_line(prompt: str, prefix: str) -> str:
    return next(line for line in prompt.splitlines() if line.startswith(prefix))


def test_behavior_and_habit_requests_route_to_trade_journal() -> None:
    line = _routing_line(_prompt(), "**Trade journal**")
    assert "behavior diagnostics" in line
    assert "habits" in line
    # Habit/behavior questions must not be claimed by the shadow-account route.
    assert "personal trading patterns" not in line


def test_strategy_extraction_and_journal_paper_accounts_route_to_shadow_account() -> None:
    line = _routing_line(_prompt(), "**Shadow Account**")
    assert "strategy extraction from a journal" in line
    assert "journal-based paper accounts" in line


def test_skill_points_strategy_extraction_at_shadow_account_consistently() -> None:
    content = SkillsLoader().get_content("trade-journal")
    assert "load the shadow-account skill" in content
    assert "does not have to run first" in content
    # The old "Phase 4c preview (not yet implemented)" guidance contradicted the
    # pointer above and told the model the feature does not exist.
    assert "not yet implemented" not in content
    assert "Phase 4c" not in content
    assert "Strategy extraction and backtesting live in the shadow-account skill" in content
