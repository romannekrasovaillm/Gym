# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pytest import fixture

from nemo_gym.openai_utils import (
    NeMoGymEasyInputMessage,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseOutputMessage,
    NeMoGymResponseOutputText,
)
from nemo_gym.server_utils import ServerClient
from resources_servers.tool_call_judge.app import (
    FailureCode,
    ToolCallJudgeResourcesServer,
    ToolCallJudgeResourcesServerConfig,
    ToolCallJudgeVerifyRequest,
    _compare_values,
    _extract_tool_call,
    _is_semantic_path,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_verify_request(
    model_output: str,
    expected_answer: dict,
) -> ToolCallJudgeVerifyRequest:
    output_message = NeMoGymResponseOutputMessage(
        id="msg_1",
        content=[NeMoGymResponseOutputText(annotations=[], text=model_output)],
    )
    response = NeMoGymResponse(
        id="test_response",
        created_at=1000,
        model="test_model",
        object="response",
        output=[output_message],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
    )
    return ToolCallJudgeVerifyRequest(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(
            input=[NeMoGymEasyInputMessage(role="user", content="test")],
        ),
        response=response,
        expected_answer=json.dumps(expected_answer),
    )


def _mock_judge_response(verdict: str) -> MagicMock:
    import orjson

    payload = {
        "id": "judge_resp",
        "created_at": 1000,
        "model": "judge",
        "object": "response",
        "output": [
            {
                "id": "msg_judge",
                "type": "message",
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": verdict, "annotations": []},
                ],
            }
        ],
        "parallel_tool_calls": False,
        "tool_choice": "auto",
        "tools": [],
    }
    mock = MagicMock()
    # get_response_json uses: orjson.loads(await response.read())
    mock.read = AsyncMock(return_value=orjson.dumps(payload))
    return mock


# ---------------------------------------------------------------------------
# Tool-call extraction
# ---------------------------------------------------------------------------

class TestExtractToolCall:

    def test_xml_wrapper(self):
        text = '<tool_call>\n{"name": "foo", "arguments": {"x": 1}}\n</tool_call>'
        result = _extract_tool_call(text)
        assert result == {"name": "foo", "arguments": {"x": 1}}

    def test_raw_json(self):
        text = '{"name": "bar", "arguments": {"a": "b"}}'
        result = _extract_tool_call(text)
        assert result == {"name": "bar", "arguments": {"a": "b"}}

    def test_with_think_tags(self):
        text = '<think>reasoning</think>{"name": "baz", "arguments": {}}'
        result = _extract_tool_call(text)
        assert result is not None
        assert result["name"] == "baz"

    def test_invalid_text(self):
        assert _extract_tool_call("just some text") is None

    def test_malformed_json(self):
        assert _extract_tool_call("<tool_call>{bad json}</tool_call>") is None


# ---------------------------------------------------------------------------
# Semantic path matching
# ---------------------------------------------------------------------------

class TestIsSemanticPath:

    def test_direct_match(self):
        assert _is_semantic_path("customizations", ["customizations"])

    def test_nested_match(self):
        assert _is_semantic_path(
            "restaurants.0.items.1.customizations",
            ["restaurants.items.customizations"],
        )

    def test_no_match(self):
        assert not _is_semantic_path("restaurant_id", ["customizations"])

    def test_suffix_match(self):
        assert _is_semantic_path("notes", ["notes"])


# ---------------------------------------------------------------------------
# Field comparison engine
# ---------------------------------------------------------------------------

class TestCompareValues:

    def test_exact_string_match(self):
        details = _compare_values("hello", "hello", "field", [], 1e-6, False)
        assert len(details) == 1
        assert details[0].match is True
        assert details[0].method == "exact"

    def test_exact_string_mismatch(self):
        details = _compare_values("hello", "world", "field", [], 1e-6, False)
        assert details[0].match is False

    def test_numeric_match(self):
        details = _compare_values(500.0, 500.0, "amount", [], 1e-6, False)
        assert details[0].match is True
        assert details[0].method == "numeric"

    def test_numeric_tolerance(self):
        details = _compare_values(500.0, 500.005, "amount", [], 0.01, False)
        assert details[0].match is True

    def test_numeric_mismatch(self):
        details = _compare_values(500.0, 600.0, "amount", [], 0.01, False)
        assert details[0].match is False

    def test_bool_match(self):
        details = _compare_values(True, True, "flag", [], 1e-6, False)
        assert details[0].match is True

    def test_bool_mismatch(self):
        details = _compare_values(True, False, "flag", [], 1e-6, False)
        assert details[0].match is False

    def test_dict_comparison(self):
        exp = {"a": 1, "b": "x"}
        pred = {"a": 1, "b": "x"}
        details = _compare_values(exp, pred, "", [], 1e-6, False)
        assert all(d.match for d in details)

    def test_dict_missing_key(self):
        exp = {"a": 1, "b": "x"}
        pred = {"a": 1}
        details = _compare_values(exp, pred, "", [], 1e-6, False)
        missing = [d for d in details if d.method == "missing"]
        assert len(missing) == 1
        assert missing[0].path == "b"

    def test_list_comparison(self):
        exp = ["R-341", "R-789"]
        pred = ["R-341", "R-789"]
        details = _compare_values(exp, pred, "ids", [], 1e-6, False)
        assert all(d.match for d in details)

    def test_list_length_mismatch(self):
        exp = [1, 2, 3]
        pred = [1, 2]
        details = _compare_values(exp, pred, "ids", [], 1e-6, False)
        assert any(not d.match for d in details)

    def test_nested_structure(self):
        exp = {"restaurants": [{"id": "R-1", "items": [{"item_id": "i-1"}]}]}
        pred = {"restaurants": [{"id": "R-1", "items": [{"item_id": "i-1"}]}]}
        details = _compare_values(exp, pred, "", [], 1e-6, False)
        assert all(d.match for d in details)

    def test_semantic_field_deferred(self):
        details = _compare_values(
            "без оливок", "убрать оливки",
            "restaurants.0.items.0.customizations",
            ["restaurants.items.customizations"],
            1e-6, False,
        )
        assert len(details) == 1
        assert details[0].method == "semantic"
        assert details[0].match is False  # placeholder

    def test_missing_predicted_value(self):
        details = _compare_values("expected", None, "field", [], 1e-6, False)
        assert details[0].match is False
        assert details[0].method == "missing"

    def test_string_encoded_numbers(self):
        details = _compare_values("500", "500.0", "price", [], 0.01, False)
        assert details[0].match is True
        assert details[0].method == "numeric"

    def test_extra_key_tolerated(self):
        exp = {"a": 1}
        pred = {"a": 1, "b": 2}
        details = _compare_values(exp, pred, "", [], 1e-6, False)
        assert all(d.match for d in details)


# ---------------------------------------------------------------------------
# Server verify – programmatic stages
# ---------------------------------------------------------------------------

class TestToolCallJudgeVerify:

    @fixture
    def server(self) -> ToolCallJudgeResourcesServer:
        config = ToolCallJudgeResourcesServerConfig(
            host="127.0.0.1",
            port=20003,
            entrypoint="",
            name="tool_call_judge_test",
            semantic_fields=["restaurants.items.customizations"],
            numeric_tolerance=0.01,
        )
        with patch("builtins.open", MagicMock()):
            srv = ToolCallJudgeResourcesServer(
                config=config,
                server_client=MagicMock(spec=ServerClient),
            )
            srv._judge_prompt_template = (
                "FIELD PATH: {field_path}\nGOLD: {expected_value}\nCANDIDATE: {predicted_value}"
            )
            return srv

    @pytest.mark.asyncio
    async def test_extraction_failure(self, server):
        req = _make_verify_request(
            "I cannot do that",
            {"name": "place_order", "arguments": {}},
        )
        resp = await server.verify(req)
        assert resp.reward == 0.0
        assert resp.failure_reason == FailureCode.TOOL_CALL_EXTRACTION_FAILED

    @pytest.mark.asyncio
    async def test_function_name_mismatch(self, server):
        req = _make_verify_request(
            json.dumps({"name": "wrong_func", "arguments": {"x": 1}}),
            {"name": "place_order", "arguments": {"x": 1}},
        )
        resp = await server.verify(req)
        assert resp.reward == 0.0
        assert resp.failure_reason == FailureCode.FUNCTION_NAME_MISMATCH

    @pytest.mark.asyncio
    async def test_exact_fields_all_match(self, server):
        tool_call = {
            "name": "place_order",
            "arguments": {
                "restaurant_id": "R-341",
                "amount": 500.0,
                "confirmed": True,
            },
        }
        req = _make_verify_request(json.dumps(tool_call), tool_call)
        resp = await server.verify(req)
        assert resp.reward == 1.0
        assert resp.failure_reason == FailureCode.NONE
        assert resp.exact_fields_passed is True

    @pytest.mark.asyncio
    async def test_exact_field_mismatch(self, server):
        expected = {
            "name": "place_order",
            "arguments": {"restaurant_id": "R-341"},
        }
        predicted = {
            "name": "place_order",
            "arguments": {"restaurant_id": "R-999"},
        }
        req = _make_verify_request(json.dumps(predicted), expected)
        resp = await server.verify(req)
        assert resp.reward == 0.0
        assert resp.failure_reason == FailureCode.FIELD_MATCH_FAILED

    @pytest.mark.asyncio
    async def test_numeric_tolerance(self, server):
        expected = {"name": "pay", "arguments": {"amount": 2350.00}}
        predicted = {"name": "pay", "arguments": {"amount": 2350.01}}
        req = _make_verify_request(json.dumps(predicted), expected)
        resp = await server.verify(req)
        assert resp.reward == 1.0

    @pytest.mark.asyncio
    async def test_xml_wrapper_extraction(self, server):
        tool_call = {"name": "place_order", "arguments": {"id": "R-1"}}
        model_text = f"Let me call the function.\n<tool_call>\n{json.dumps(tool_call)}\n</tool_call>"
        req = _make_verify_request(model_text, tool_call)
        resp = await server.verify(req)
        assert resp.reward == 1.0
        assert resp.extracted_name == "place_order"


# ---------------------------------------------------------------------------
# Server verify – semantic fields with LLM judge
# ---------------------------------------------------------------------------

class TestToolCallJudgeWithLLM:

    @fixture
    def server_with_judge(self) -> ToolCallJudgeResourcesServer:
        config = ToolCallJudgeResourcesServerConfig(
            host="127.0.0.1",
            port=20004,
            entrypoint="",
            name="tool_call_judge_test_llm",
            judge_model_server={"name": "test_judge", "type": "responses_api_models"},
            judge_responses_create_params=NeMoGymResponseCreateParamsNonStreaming(
                input=[NeMoGymEasyInputMessage(role="user", content="test")],
            ),
            semantic_fields=["restaurants.items.customizations", "notes"],
            numeric_tolerance=0.01,
        )
        with patch("builtins.open", MagicMock()):
            srv = ToolCallJudgeResourcesServer(
                config=config,
                server_client=MagicMock(spec=ServerClient),
            )
            srv._judge_prompt_template = (
                "FIELD PATH: {field_path}\nGOLD: {expected_value}\nCANDIDATE: {predicted_value}"
            )
            return srv

    @pytest.mark.asyncio
    async def test_semantic_field_passes_with_judge(self, server_with_judge):
        expected = {
            "name": "place_order",
            "arguments": {
                "restaurants": [
                    {"restaurant_id": "R-341", "items": [
                        {"item_id": "item-12", "customizations": "без оливок"},
                    ]},
                ],
            },
        }
        predicted = {
            "name": "place_order",
            "arguments": {
                "restaurants": [
                    {"restaurant_id": "R-341", "items": [
                        {"item_id": "item-12", "customizations": "убрать оливки"},
                    ]},
                ],
            },
        }
        req = _make_verify_request(json.dumps(predicted), expected)
        server_with_judge.server_client.post = AsyncMock(
            return_value=_mock_judge_response("[[A=B]]"),
        )

        resp = await server_with_judge.verify(req)
        assert resp.reward == 1.0
        assert resp.semantic_fields_passed is True
        assert len(resp.judge_evaluations) == 1

    @pytest.mark.asyncio
    async def test_semantic_field_fails_with_judge(self, server_with_judge):
        expected = {
            "name": "place_order",
            "arguments": {
                "restaurants": [
                    {"restaurant_id": "R-341", "items": [
                        {"item_id": "item-12", "customizations": "без оливок"},
                    ]},
                ],
            },
        }
        predicted = {
            "name": "place_order",
            "arguments": {
                "restaurants": [
                    {"restaurant_id": "R-341", "items": [
                        {"item_id": "item-12", "customizations": "с двойным сыром"},
                    ]},
                ],
            },
        }
        req = _make_verify_request(json.dumps(predicted), expected)
        server_with_judge.server_client.post = AsyncMock(
            return_value=_mock_judge_response("[[A!=B]]"),
        )

        resp = await server_with_judge.verify(req)
        assert resp.reward == 0.0
        assert resp.failure_reason == FailureCode.SEMANTIC_CHECK_FAILED

    @pytest.mark.asyncio
    async def test_exact_fail_skips_judge(self, server_with_judge):
        """If exact fields fail, LLM judge is never called."""
        expected = {
            "name": "place_order",
            "arguments": {
                "restaurant_id": "R-341",
                "restaurants": [{"restaurant_id": "R-341", "items": [
                    {"item_id": "item-12", "customizations": "без оливок"},
                ]}],
            },
        }
        predicted = {
            "name": "place_order",
            "arguments": {
                "restaurant_id": "R-WRONG",
                "restaurants": [{"restaurant_id": "R-341", "items": [
                    {"item_id": "item-12", "customizations": "убрать оливки"},
                ]}],
            },
        }
        req = _make_verify_request(json.dumps(predicted), expected)

        resp = await server_with_judge.verify(req)
        assert resp.reward == 0.0
        assert resp.failure_reason == FailureCode.FIELD_MATCH_FAILED
        # Judge should NOT have been called.
        assert len(resp.judge_evaluations) == 0
