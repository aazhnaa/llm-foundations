from types import SimpleNamespace

import agent


class FakeLLM:
    """Plays back scripted responses. Records how many calls were made."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0
        self.models = self  # so llm.models.generate_content works

    def generate_content(self, model, contents, config):
        self.calls += 1
        return self._responses.pop(0)


def tool_call_response(name, args):
    call = SimpleNamespace(name=name, args=args)
    content = SimpleNamespace(role="model", parts=[])
    return SimpleNamespace(
        function_calls=[call],
        text=None,
        candidates=[SimpleNamespace(content=content)],
    )


def text_response(text):
    return SimpleNamespace(function_calls=None, text=text, candidates=[])


def test_no_tool_needed():
    llm = FakeLLM([text_response("4")])
    assert agent.run_agent("2+2?", llm=llm) == "4"
    assert llm.calls == 1


def test_one_tool_then_answer():
    llm = FakeLLM(
        [
            tool_call_response("get_weather_mock", {"city": "Patna"}),
            text_response("It is 24C and hazy."),
        ]
    )
    assert agent.run_agent("weather in Patna?", llm=llm) == "It is 24C and hazy."
    assert llm.calls == 2


def test_bad_arguments_do_not_crash_loop():
    llm = FakeLLM(
        [
            tool_call_response("create_ticket", {"title": "x", "priority": "urgent"}),
            text_response("Sorry, I need a valid title and priority."),
        ]
    )
    out = agent.run_agent("make a ticket", llm=llm)
    assert "valid title" in out


def test_step_limit_gives_final_summary(monkeypatch):
    monkeypatch.setattr(agent, "MAX_STEPS", 2)
    llm = FakeLLM(
        [
            tool_call_response("get_weather_mock", {"city": "Patna"}),
            tool_call_response("get_weather_mock", {"city": "Delhi"}),
            text_response("I checked two cities."),  # the final no-tools call
        ]
    )
    assert agent.run_agent("loop forever", llm=llm) == "I checked two cities."
    assert llm.calls == 3
