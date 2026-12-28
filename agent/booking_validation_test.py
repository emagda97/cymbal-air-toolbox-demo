# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for booking a flight that booking validation rejects (#252).

These run the real LangGraph graph with a scripted model and fake Toolbox
tools, so no Vertex AI or Toolbox server is needed.
"""

import asyncio
import json
import logging
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator, Sequence
from unittest.mock import patch

import pytest
import yaml  # type: ignore[import-untyped]
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langchain_google_vertexai._image_utils import ImageBytesLoader
from langchain_google_vertexai.chat_models import _parse_chat_history_gemini

from agent import agent as agent_module
from agent import react_graph

REPO_ROOT = Path(__file__).parent.parent

FLIGHT = {
    "airline": "WN",
    "flight_number": "2346",
    "departure_airport": "SFO",
    "arrival_airport": "LAX",
    "departure_time": "2025-01-01 09:59:00",
    "arrival_time": "2025-01-01 11:17:00",
}
RETURN_FLIGHT = {
    "airline": "WN",
    "flight_number": "2347",
    "departure_airport": "LAX",
    "arrival_airport": "SFO",
    "departure_time": "2025-01-05 13:00:00",
    "arrival_time": "2025-01-05 14:20:00",
}
SEARCH_CALL = {
    "id": "s1",
    "name": "search_flights_by_number",
    "args": {"airline": "WN", "flight_number": "2346"},
}

Policy = Callable[[Sequence[BaseMessage]], AIMessage]


def booking(airline: str = "WN", call_id: str = "", **changes: str) -> dict[str, Any]:
    """An insert_ticket call for FLIGHT, with a new id unless one is given."""
    return {
        "id": call_id or str(uuid.uuid4()),
        "name": "insert_ticket",
        "args": {**FLIGHT, "airline": airline, **changes},
    }


def validate(args: dict) -> str:
    """Like the validate_ticket SQL: the airline code and the flight must match."""
    for flight in (FLIGHT, RETURN_FLIGHT):
        if (
            str(args.get("airline", "")).upper() == flight["airline"]
            and args.get("flight_number") == flight["flight_number"]
            and args.get("departure_airport") == flight["departure_airport"]
            and args.get("departure_time") == flight["departure_time"]
        ):
            return json.dumps(flight)
    return "null"


class FakeTool:
    def __init__(self, name: str, fn: Callable[[dict], str]) -> None:
        self.name = name
        self.fn = fn
        self.calls: list[dict[str, Any]] = []
        # Read by react_graph.__get_tool_to_run.
        self._ToolboxTool__core_tool = SimpleNamespace(
            _required_authz_tokens=[], _required_authn_params={}
        )

    def add_auth_token_getters(self, _getters):
        return self

    async def ainvoke(self, args):
        self.calls.append(args)
        return self.fn(args)


def echo(messages: Sequence[BaseMessage]) -> AIMessage:
    return AIMessage(content=f"You said: {messages[-1].content}")


class FakeModel:
    """Replies with `policy(messages)`, and records the messages it was sent."""

    def __init__(self) -> None:
        self.policy: Policy = echo
        self.histories: list[list[BaseMessage]] = []

    def reply(self, prompt_value) -> AIMessage:
        messages = prompt_value.to_messages()
        self.histories.append(messages)
        return self.policy(messages)


def on_user_message(calls: Callable[[], list[dict[str, Any]]]) -> Policy:
    """Makes `calls()` when the user speaks, and only answers otherwise."""

    def policy(messages: Sequence[BaseMessage]) -> AIMessage:
        if isinstance(messages[-1], HumanMessage):
            return AIMessage(content="", tool_calls=calls())
        return AIMessage(content="Sorry, I couldn't book that flight.")

    return policy


@pytest.fixture
def tools() -> SimpleNamespace:
    return SimpleNamespace(
        insert_ticket=FakeTool("insert_ticket", lambda _: "null"),
        validate_ticket=FakeTool("validate_ticket", validate),
        search_flights_by_number=FakeTool(
            "search_flights_by_number", lambda _: json.dumps(FLIGHT)
        ),
    )


@pytest.fixture
def model() -> FakeModel:
    return FakeModel()


@pytest.fixture
def fake_backends(tools: SimpleNamespace, model: FakeModel) -> Iterator[None]:
    """While active, new graphs use the fake tools and the scripted model."""

    class FakeChatVertexAI:
        def __init__(self, **_: Any) -> None:
            pass

        def bind_tools(self, _tools):
            return RunnableLambda(model.reply)

    async def initialize_tools():
        return (
            [tools.insert_ticket, tools.search_flights_by_number],
            tools.insert_ticket,
            tools.validate_ticket,
        )

    with (
        patch.object(agent_module, "initialize_tools", initialize_tools),
        patch.object(react_graph, "ChatVertexAI", FakeChatVertexAI),
    ):
        yield


@pytest.fixture
def agent(fake_backends: None) -> agent_module.Agent:
    a = agent_module.Agent()
    session: dict[str, Any] = {}
    asyncio.run(a.user_session_create(session))
    a.session_id = session["uuid"]  # type: ignore[attr-defined]
    # Signed in, so that insert_ticket is routed to booking validation.
    a.set_user_session_header(session["uuid"], "id-token")
    return a


@pytest.fixture
def client(fake_backends: None, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """A signed-in browser session on the FastAPI app."""
    # The app serves templates and static files relative to the working dir.
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    import app as app_module

    app = app_module.init_app(client_id="client-id", middleware_secret="secret")
    c = TestClient(app)
    assert c.get("/").status_code == 200
    agent = app.state.agent
    (session_id,) = agent._user_sessions
    agent.set_user_session_header(session_id, "id-token")
    return c


def invoke(agent, prompt):
    return asyncio.run(agent.user_session_invoke(agent.session_id, prompt))


def state(agent):
    return agent._langgraph_app.get_state(agent.get_config(agent.session_id))


def messages(agent) -> list[BaseMessage]:
    return state(agent).values["messages"]


def tool_results(agent) -> dict[str, str]:
    return {
        m.tool_call_id: str(m.content)
        for m in messages(agent)
        if isinstance(m, ToolMessage)
    }


def unanswered(history: Sequence[BaseMessage]) -> list[str | None]:
    """Ids of tool calls without a ToolMessage."""
    answered = {m.tool_call_id for m in history if isinstance(m, ToolMessage)}
    return [
        call["id"]
        for m in history
        if isinstance(m, AIMessage)
        for call in m.tool_calls
        if call["id"] not in answered
    ]


def assert_gemini_gets_a_response_per_call(history: Sequence[BaseMessage]) -> None:
    """Checks the turns that langchain_google_vertexai sends to Gemini.

    Gemini needs each model turn with function calls to be followed by a turn
    with as many function responses.
    """
    _, contents = _parse_chat_history_gemini(list(history), ImageBytesLoader())
    for i, content in enumerate(contents):
        calls = sum(1 for part in content.parts if part.function_call.name)
        if calls:
            assert i + 1 < len(contents), f"no responses to the {calls} calls"
            responses = sum(
                1 for part in contents[i + 1].parts if part.function_response.name
            )
            assert (content.role, contents[i + 1].role, responses) == (
                "model",
                "function",
                calls,
            )


def assert_gemini_gets_valid_histories(model: FakeModel) -> None:
    for history in model.histories:
        assert_gemini_gets_a_response_per_call(history)


NOT_FOUND_SOUTHWEST_2346 = (
    "I couldn't find flight Southwest 2346 from SFO departing 2025-01-01 09:59:00. "
    "Please check the airline, flight number, departure airport and departure "
    "time, and try again. It may help to give the airline's 2-letter code, for "
    "example CY for Cymbal Air, UA for United Airlines or WN for Southwest "
    "Airlines."
)


def retry_with_the_code(history: Sequence[BaseMessage]) -> AIMessage:
    """Books with the airline name, and retries with the code when told to."""
    if isinstance(history[-1], HumanMessage) and history[-1].content == (
        "book Southwest 2346"
    ):
        return AIMessage(content="", tool_calls=[booking("Southwest", "b1")])
    if isinstance(history[-1], ToolMessage) and "2-letter airline code" in str(
        history[-1].content
    ):
        return AIMessage(content="", tool_calls=[booking("WN", "b2")])
    return echo(history)


# Retry when the airline isn't a code (#252).


def test_model_retries_with_the_airline_code(agent, tools, model):
    model.policy = retry_with_the_code

    response = invoke(agent, "book Southwest 2346")

    assert response["confirmation"]["tool"] == "insert_ticket"
    assert response["confirmation"]["params"] == FLIGHT
    assert [c["airline"] for c in tools.validate_ticket.calls] == ["Southwest", "WN"]
    assert tools.insert_ticket.calls == []
    # The model was told what was wrong, in a history that Gemini accepts.
    assert tool_results(agent)["b1"] == (
        react_graph.FLIGHT_NOT_FOUND_TOOL_RESULT
        + react_graph.AIRLINE_NOT_A_CODE_TOOL_RESULT.format(airline="Southwest")
        + react_graph.RETRY_TOOL_RESULT
    )
    assert_gemini_gets_valid_histories(model)

    asyncio.run(agent.user_session_insert_ticket(agent.session_id))
    assert tools.insert_ticket.calls == [FLIGHT]


def test_booking_ends_when_the_retry_fails_too(agent, tools, model):
    model.policy = lambda _: AIMessage(content="", tool_calls=[booking("Southwest")])

    response = invoke(agent, "book Southwest 2346")

    assert "confirmation" not in response
    assert response["output"] == NOT_FOUND_SOUTHWEST_2346
    # One try, and one retry.
    assert len(model.histories) == 2
    assert len(tools.validate_ticket.calls) == 2
    assert tools.insert_ticket.calls == []
    assert list(tool_results(agent).values())[-1].endswith(
        react_graph.USER_TOLD_TOOL_RESULT
    )
    assert unanswered(messages(agent)) == []
    # The run ended, so the next message starts a new one.
    assert state(agent).next == ()
    model.policy = echo
    assert invoke(agent, "hi")["output"] == "You said: hi"
    assert_gemini_gets_valid_histories(model)


def test_final_message_describes_the_first_rejected_call(agent, tools, model):
    def policy(history: Sequence[BaseMessage]) -> AIMessage:
        if isinstance(history[-1], HumanMessage):
            return AIMessage(content="", tool_calls=[booking("Southwest")])
        # The retry uses the code, but also changes the time.
        call = booking("WN", departure_time="2025-01-01 10:00:00")
        return AIMessage(content="", tool_calls=[call])

    model.policy = policy

    response = invoke(agent, "book Southwest 2346 at 9:59")

    # What the user asked for, with the hint about the airline name.
    assert response["output"] == NOT_FOUND_SOUTHWEST_2346


def test_retry_is_capped_across_other_tool_calls(agent, tools, model):
    def policy(history: Sequence[BaseMessage]) -> AIMessage:
        last = history[-1]
        if isinstance(last, HumanMessage):
            return AIMessage(content="", tool_calls=[booking("Southwest", "b1")])
        if isinstance(last, ToolMessage) and last.name == "insert_ticket":
            return AIMessage(content="", tool_calls=[SEARCH_CALL])
        return AIMessage(content="", tool_calls=[booking("Southwest", "b2")])

    model.policy = policy

    response = invoke(agent, "book Southwest 2346")

    assert len(model.histories) == 3
    assert response["output"] == NOT_FOUND_SOUTHWEST_2346
    assert unanswered(messages(agent)) == []


def test_empty_reply_after_a_rejection_falls_back_to_the_message(agent, tools, model):
    model.policy = lambda history: (
        AIMessage(content="", tool_calls=[booking("Southwest")])
        if isinstance(history[-1], HumanMessage)
        else AIMessage(content=" ")
    )

    response = invoke(agent, "book Southwest 2346")

    assert response["output"] == NOT_FOUND_SOUTHWEST_2346
    assert messages(agent)[-1].content == NOT_FOUND_SOUTHWEST_2346
    assert len(model.histories) == 2


def test_model_reply_after_a_rejection_is_kept(agent, tools, model):
    model.policy = on_user_message(lambda: [booking("Southwest")])

    response = invoke(agent, "book Southwest 2346")

    assert response["output"] == "Sorry, I couldn't book that flight."


def test_empty_reply_without_a_rejection_is_unchanged(agent, tools, model):
    model.policy = lambda _: AIMessage(content="")

    assert invoke(agent, "hi")["output"] == ""


# No retry when the airline is already a code.


def test_unknown_flight_with_a_code_ends_without_a_retry(agent, tools, model):
    model.policy = lambda _: AIMessage(
        content="", tool_calls=[booking("WN", "b1", flight_number="9999")]
    )

    response = invoke(agent, "book WN 9999")

    assert response["output"] == (
        "I couldn't find flight WN 9999 from SFO departing 2025-01-01 09:59:00. "
        "Please check the airline, flight number, departure airport and "
        "departure time, and try again."
    )
    # The model isn't asked to correct details it could only guess.
    assert len(model.histories) == 1
    assert len(tools.validate_ticket.calls) == 1
    assert tool_results(agent) == {
        "b1": react_graph.FLIGHT_NOT_FOUND_TOOL_RESULT
        + react_graph.USER_TOLD_TOOL_RESULT
    }
    assert unanswered(messages(agent)) == []
    assert state(agent).next == ()
    model.policy = echo
    assert invoke(agent, "hi")["output"] == "You said: hi"
    assert_gemini_gets_valid_histories(model)


def test_other_calls_are_answered_when_the_run_ends(agent, tools, model):
    model.policy = lambda _: AIMessage(
        content="", tool_calls=[SEARCH_CALL, booking("WN", "b1", flight_number="9999")]
    )

    invoke(agent, "book WN 9999")

    assert tool_results(agent) == {
        "s1": react_graph.NOT_EXECUTED_TOOL_RESULT,
        "b1": react_graph.FLIGHT_NOT_FOUND_TOOL_RESULT
        + react_graph.USER_TOLD_TOOL_RESULT,
    }
    model.policy = echo
    invoke(agent, "hi")
    assert_gemini_gets_valid_histories(model)


# Validation errors are not the user's fault.


def test_toolbox_error_text_ends_the_run(agent, tools, model, caplog):
    # Toolbox returns tool errors as text over MCP.
    tools.validate_ticket.fn = lambda _: "error: unable to execute query"
    model.policy = lambda _: AIMessage(
        content="", tool_calls=[SEARCH_CALL, booking("WN", "b1")]
    )

    with caplog.at_level(logging.ERROR):
        response = invoke(agent, "book WN 2346")

    assert response["output"] == react_graph.VALIDATION_ERROR_MESSAGE
    assert len(model.histories) == 1
    assert tool_results(agent) == {
        "s1": react_graph.NOT_EXECUTED_TOOL_RESULT,
        "b1": react_graph.VALIDATION_ERROR_TOOL_RESULT,
    }
    assert unanswered(messages(agent)) == []
    assert "Booking validation failed" in caplog.text
    model.policy = echo
    invoke(agent, "hi")
    assert_gemini_gets_valid_histories(model)


def test_validation_exception_ends_the_run(agent, tools, model, caplog):
    def toolbox_down(_: dict) -> str:
        raise ConnectionError("Cannot connect to host toolbox:5000")

    tools.validate_ticket.fn = toolbox_down
    model.policy = lambda _: AIMessage(content="", tool_calls=[booking("WN", "b1")])

    with caplog.at_level(logging.ERROR):
        response = invoke(agent, "book WN 2346")

    assert response["output"] == (
        "I couldn't check that flight right now. Please try again."
    )
    # The model isn't asked to change the details.
    assert len(model.histories) == 1
    assert len(tools.validate_ticket.calls) == 1
    assert tool_results(agent)["b1"] == react_graph.VALIDATION_ERROR_TOOL_RESULT
    assert "Booking validation failed" in caplog.text
    assert "ConnectionError" in caplog.text
    assert state(agent).next == ()


def test_validation_exception_on_the_retry_ends_the_run(agent, tools, model):
    def fail_on_the_retry(args: dict) -> str:
        if len(tools.validate_ticket.calls) > 1:
            raise ConnectionError("Cannot connect to host toolbox:5000")
        return validate(args)

    tools.validate_ticket.fn = fail_on_the_retry
    model.policy = retry_with_the_code

    response = invoke(agent, "book Southwest 2346")

    assert response["output"] == react_graph.VALIDATION_ERROR_MESSAGE
    assert len(model.histories) == 2
    assert tool_results(agent)["b2"] == react_graph.VALIDATION_ERROR_TOOL_RESULT
    assert unanswered(messages(agent)) == []


# Confirmation flow.


def test_airline_code_still_gets_a_confirmation(agent, tools, model):
    model.policy = on_user_message(lambda: [booking("WN")])

    response = invoke(agent, "book WN 2346")

    assert response["confirmation"]["tool"] == "insert_ticket"
    assert response["confirmation"]["params"] == FLIGHT
    assert tools.insert_ticket.calls == []

    asyncio.run(agent.user_session_insert_ticket(agent.session_id))
    assert tools.insert_ticket.calls == [FLIGHT]


def test_declining_still_goes_back_to_the_model(agent, tools, model):
    model.policy = on_user_message(lambda: [booking("WN")])
    invoke(agent, "book WN 2346")

    model.policy = echo
    response = asyncio.run(agent.user_session_decline_ticket(agent.session_id))

    assert response["output"] == "You said: I changed my mind. Decline ticket booking."
    assert tools.insert_ticket.calls == []


def test_declining_after_a_retry_goes_back_to_the_model(agent, tools, model):
    model.policy = retry_with_the_code
    assert invoke(agent, "book Southwest 2346")["confirmation"]["params"] == FLIGHT

    response = asyncio.run(agent.user_session_decline_ticket(agent.session_id))

    assert response["output"] == "You said: I changed my mind. Decline ticket booking."
    assert tools.insert_ticket.calls == []
    assert state(agent).next == ()


def test_new_message_while_a_card_is_pending_does_not_book(agent, tools, model):
    model.policy = on_user_message(lambda: [booking("WN")])
    invoke(agent, "book WN 2346")
    assert state(agent).next == ("insert_ticket",)

    model.policy = echo
    response = invoke(agent, "what's the weather?")

    assert response["output"] == "You said: what's the weather?"
    assert tools.insert_ticket.calls == []
    assert state(agent).next == ()


def test_two_bookings_in_one_message_are_both_answered(agent, tools, model):
    return_booking = {
        "id": "b2",
        "name": "insert_ticket",
        "args": {**RETURN_FLIGHT, "airline": "Southwest"},
    }
    model.policy = on_user_message(lambda: [booking("Southwest", "b1"), return_booking])

    response = invoke(agent, "book Southwest 2346 and the return 2347")

    assert response["output"] == "Sorry, I couldn't book that flight."
    results = tool_results(agent)
    assert results["b1"].startswith(react_graph.FLIGHT_NOT_FOUND_TOOL_RESULT)
    assert results["b2"] == react_graph.NOT_EXECUTED_BOOKING_TOOL_RESULT
    assert unanswered(messages(agent)) == []
    assert_gemini_gets_valid_histories(model)


def test_booking_is_validated_when_it_is_not_the_first_call(agent, tools, model):
    model.policy = on_user_message(lambda: [SEARCH_CALL, booking("Southwest", "b1")])

    invoke(agent, "book Southwest 2346")

    assert tools.validate_ticket.calls[0] == {**FLIGHT, "airline": "Southwest"}
    assert tools.search_flights_by_number.calls == []
    results = tool_results(agent)
    assert results["s1"] == react_graph.NOT_EXECUTED_TOOL_RESULT
    assert results["b1"].startswith(react_graph.FLIGHT_NOT_FOUND_TOOL_RESULT)
    assert unanswered(messages(agent)) == []
    assert_gemini_gets_valid_histories(model)


def test_valid_booking_after_another_call_gets_a_confirmation(agent, tools, model):
    model.policy = on_user_message(lambda: [SEARCH_CALL, booking("WN")])

    response = invoke(agent, "book WN 2346")

    assert response["confirmation"]["params"] == FLIGHT


# HTTP: the FastAPI app with the real graph.


def test_chat_returns_the_rejection_message(client, tools, model):
    model.policy = lambda _: AIMessage(content="", tool_calls=[booking("Southwest")])

    response = client.post("/chat", json={"prompt": "book Southwest 2346"})

    assert response.status_code == 200
    body = json.loads(response.text)
    assert body["type"] == "message"
    assert body["content"] == f"<p>{NOT_FOUND_SOUTHWEST_2346}</p>"
    assert [t["tool_call_id"] for t in body["trace"]] == ["insert_ticket"] * 2
    assert tools.insert_ticket.calls == []


def test_chat_escapes_model_supplied_values(client, model):
    airline = "<img src=x onerror=alert(1)>"
    model.policy = lambda _: AIMessage(content="", tool_calls=[booking(airline)])

    body = json.loads(client.post("/chat", json={"prompt": "book it"}).text)

    assert body["type"] == "message"
    assert "<img" not in body["content"]
    assert "&lt;img src=x onerror=alert(1)&gt;" in body["content"]


def test_book_flight_after_a_successful_retry(client, tools, model):
    model.policy = retry_with_the_code

    response = client.post("/chat", json={"prompt": "book Southwest 2346"})

    body = json.loads(response.text)
    assert body["type"] == "confirmation"
    assert body["content"]["params"] == FLIGHT
    assert body["trace"][0]["results"].startswith(
        react_graph.FLIGHT_NOT_FOUND_TOOL_RESULT
    )
    assert tools.insert_ticket.calls == []

    response = client.post("/book/flight")

    assert response.status_code == 200
    assert response.text == "Your flight has been successfully booked."
    assert tools.insert_ticket.calls == [FLIGHT]


# Helpers.


def test_is_airline_code():
    for code in ("WN", "wn", "U2", "9W"):
        assert react_graph.is_airline_code(code), code
    for not_a_code in ("", "W", "SWA", "Southwest", "W N", "٣٤", "ÉÉ"):
        assert not react_graph.is_airline_code(not_a_code), not_a_code


def test_tool_result_for_a_3_letter_code_does_not_call_it_a_name():
    result = react_graph.booking_rejected_tool_result({"airline": "SWA"}, True)

    assert "must be the 2-letter airline code" in result
    assert "you passed 'SWA'" in result
    assert "name" not in result


def test_user_message_leaves_out_missing_fields():
    assert react_graph.booking_rejected_message([{"airline": "Delta"}]) == (
        "I couldn't find flight Delta. Please check the airline, flight number, "
        "departure airport and departure time, and try again."
        + react_graph.AIRLINE_CODE_HINT
    )
    assert react_graph.booking_rejected_message([{}]) == (
        "I couldn't find that flight. Please check the airline, flight number, "
        "departure airport and departure time, and try again."
    )


def test_user_message_hint_comes_from_any_rejected_call():
    code_then_name = [{"airline": "WN"}, {"airline": "Southwest"}]
    assert react_graph.booking_rejected_message(code_then_name) == (
        "I couldn't find flight WN. Please check the airline, flight number, "
        "departure airport and departure time, and try again."
        + react_graph.AIRLINE_CODE_HINT
    )
    assert react_graph.AIRLINE_CODE_HINT not in (
        react_graph.booking_rejected_message([{"airline": "WN"}])
    )


def test_user_message_escapes_model_supplied_values():
    message = react_graph.booking_rejected_message(
        [
            {
                "airline": "<b>",
                "flight_number": "1&2",
                "departure_airport": '"SFO"',
                "departure_time": "<script>",
            }
        ]
    )

    assert message.startswith(
        "I couldn't find flight &lt;b&gt; 1&amp;2 from &quot;SFO&quot; departing "
        "&lt;script&gt;."
    )


def test_response_check_fails_cleanly_on_unanswered_calls():
    history = [
        HumanMessage(content="hi"),
        AIMessage(content="", tool_calls=[booking()]),
    ]

    with pytest.raises(AssertionError, match="no responses"):
        assert_gemini_gets_a_response_per_call(history)


def test_model_facing_tool_descriptions_ask_for_the_airline_code():
    with open(REPO_ROOT / "tools.yaml") as f:
        config = yaml.safe_load(f)
    model_tools = config["toolsets"]["cymbal_air"]
    for name in ("insert_ticket", "search_flights_by_number"):
        # The model only sees the tools in the toolset.
        assert name in model_tools
        params = {p["name"]: p for p in config["tools"][name]["parameters"]}
        description = params["airline"]["description"]
        assert "2-letter code" in description, name
        assert "Not the airline name" in description, name
    assert "2-letter code" in config["tools"]["insert_ticket"]["description"]
