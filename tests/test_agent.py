from test_engine import make_engine

from src.agent import Action, Agent


def run(request, **kwargs):
    return Agent(make_engine(), **kwargs).run(request)


def test_agent_searches_for_a_question():
    result = run("Why did Alice follow the White Rabbit down the hole?")
    assert result.tools_used[0] == "search_documents"
    assert "Rabbit" in result.answer
    assert result.citations
    assert result.stopped_reason == "planner finished"


def test_agent_calculator_only_for_arithmetic():
    result = run("What is 191 + 234 + 543?")
    assert result.tools_used == ["calculator"]
    assert "968" in result.answer


def test_agent_summarises_named_chapter():
    result = run("Summarise Frankenstein chapter 5")
    assert result.tools_used == ["summarise_document"]
    assert "Frankenstein" in result.answer
    assert result.citations


def test_agent_corpus_stats():
    result = run("How many chunks are in the corpus?")
    assert result.tools_used == ["corpus_stats"]
    assert "3 books" in result.answer


def test_agent_compound_request_is_multi_step():
    result = run(
        "Why did Alice follow the White Rabbit, and calculate 191 + 234?"
    )
    assert result.tools_used == ["search_documents", "calculator"]
    assert "425" in result.answer
    assert len(result.steps) == 2


def test_agent_expands_context_when_asked():
    result = run(
        "Who are the Morlocks underground? Give me more context around "
        "the best passage."
    )
    assert result.tools_used == ["search_documents", "expand_context"]
    assert result.steps[1].arguments["chunk_id"]


def test_agent_step_log_is_inspectable():
    result = run("What is 2 * 21?")
    log = result.format_log()
    assert "calculator" in log
    assert "reason:" in log
    step = result.steps[0]
    assert step.index == 1
    assert step.ok
    assert step.latency_ms >= 0
    assert step.summary


class EndlessPlanner:
    def next_action(self, state):
        return Action("calculator", {"expression": "1 + 1"}, "test loop")


def test_agent_respects_step_limit():
    result = run("loop forever", planner=EndlessPlanner(), max_steps=3)
    assert len(result.steps) == 3
    assert result.stopped_reason == "step limit reached (3)"
    assert "step limit" in result.answer


def test_agent_logs_tool_errors_without_crashing():
    result = run("Summarise Frankenstein chapter 99")
    assert result.tools_used == ["summarise_document"]
    assert not result.steps[0].ok
    assert "could not complete" in result.answer.lower()


def test_agent_rejects_empty_request():
    agent = Agent(make_engine())
    try:
        agent.run("   ")
    except ValueError:
        pass
    else:
        raise AssertionError("empty request should raise ValueError")
