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
"""Tool-call verifier for RLVR.

Multi-stage verification pipeline for structured tool-call generation tasks.
Combines programmatic checks (JSON parsing, schema validation, exact field
matching) with an LLM-as-judge fallback for free-text / semantic fields.

Pipeline stages:
    1. Tool-call extraction  – parse <tool_call> or JSON from model output
    2. Function name check   – exact match against expected function name
    3. Schema validation     – validate against the tool's JSON schema
    4. Field-level matching  – exact match for IDs, numbers, booleans, enums
    5. LLM judge (fallback)  – semantic comparison for free-text fields only
"""
from __future__ import annotations

import asyncio
import json
import math
import re
from contextlib import nullcontext
from enum import Enum
from typing import Any, Optional

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict

from nemo_gym.base_resources_server import (
    BaseResourcesServerConfig,
    BaseRunRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    SimpleResourcesServer,
)
from nemo_gym.config_types import ModelServerRef
from nemo_gym.openai_utils import (
    NeMoGymEasyInputMessage,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
)
from nemo_gym.server_utils import get_response_json


# ---------------------------------------------------------------------------
# Failure codes
# ---------------------------------------------------------------------------

class FailureCode(str, Enum):
    NONE = "none"
    TOOL_CALL_EXTRACTION_FAILED = "tool_call_extraction_failed"
    FUNCTION_NAME_MISMATCH = "function_name_mismatch"
    SCHEMA_VALIDATION_FAILED = "schema_validation_failed"
    FIELD_MATCH_FAILED = "field_match_failed"
    SEMANTIC_CHECK_FAILED = "semantic_check_failed"
    UNKNOWN_ERROR = "unknown_error"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

class ToolCallJudgeResourcesServerConfig(BaseResourcesServerConfig):
    name: str = "tool_call_judge"

    # LLM judge settings (used only for semantic fields)
    judge_model_server: Optional[ModelServerRef] = None
    judge_responses_create_params: Optional[NeMoGymResponseCreateParamsNonStreaming] = None
    judge_endpoint_max_concurrency: Optional[int] = 64
    judge_prompt_template_fpath: str = "prompt_templates/tool_call_judge.txt"
    judge_equal_label: str = "[[A=B]]"
    judge_not_equal_label: str = "[[A!=B]]"
    check_twice_swap: bool = False
    reward_if_swap_fails: float = 0.0

    # Paths within the arguments object whose values should be compared
    # semantically (via LLM judge) rather than by exact match.
    # Uses dot-notation for nesting, e.g. "restaurants.items.customizations".
    # A path matches any array element at that level automatically.
    semantic_fields: list[str] = []

    # Numeric comparison tolerance (relative).  Two numbers a, b are
    # considered equal when  |a - b| <= numeric_tolerance * max(|a|, |b|).
    numeric_tolerance: float = 1e-6

    # If True, treat array fields as order-insensitive (set comparison).
    # Matching is by best-effort: each expected element must find a match
    # in the predicted array.  When False, arrays are compared index-by-index.
    array_order_insensitive: bool = False

    # JSON-schema dict for the tool's arguments.  When provided, predicted
    # arguments are validated against it before field comparison.
    tool_schema: Optional[dict[str, Any]] = None


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class ToolCallJudgeRunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")

    uuid: Optional[str | int] = None
    expected_answer: Optional[str] = None
    metadata: Optional[dict[str, Any]] = None


class ToolCallJudgeVerifyRequest(ToolCallJudgeRunRequest, BaseVerifyRequest):
    pass


class JudgeEvaluation(BaseModel):
    responses_create_params: NeMoGymResponseCreateParamsNonStreaming
    response: NeMoGymResponse
    verdict_label: Optional[str] = None


class FieldMatchDetail(BaseModel):
    path: str
    expected: Any = None
    predicted: Any = None
    match: bool
    method: str  # "exact", "numeric", "semantic", "missing"


class ToolCallJudgeVerifyResponse(BaseVerifyResponse):
    uuid: Optional[str | int] = None
    expected_answer: str
    model_output: str
    extracted_name: Optional[str] = None
    extracted_arguments: Optional[dict] = None
    schema_check_passed: bool = False
    field_match_details: list[FieldMatchDetail] = []
    exact_fields_passed: bool = False
    semantic_fields_passed: bool = False
    failure_reason: Optional[FailureCode] = None
    judge_evaluations: list[JudgeEvaluation] = []
    metadata: Optional[dict[str, Any]] = None


# ---------------------------------------------------------------------------
# Extraction helpers
# ---------------------------------------------------------------------------

_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*(\{.*?\})\s*</tool_call>",
    re.DOTALL,
)


def _extract_tool_call(text: str) -> Optional[dict]:
    """Extract a tool call dict from model output.

    Supports two formats:
      1. ``<tool_call>{...}</tool_call>`` XML wrapper
      2. Raw JSON object with "name" and "arguments" keys
    """
    # Try <tool_call> tags first.
    m = _TOOL_CALL_RE.search(text)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass

    # Strip thinking tags if present.
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()

    # Try parsing the whole remaining text as JSON.
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    # Try to find a JSON object with "name" in it.
    for match in re.finditer(r"\{[^{}]*\"name\"[^{}]*\{.*?\}[^{}]*\}", text, re.DOTALL):
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict) and "name" in obj:
                return obj
        except json.JSONDecodeError:
            continue

    return None


def _extract_last_assistant_text(body: BaseVerifyRequest) -> str:
    for o in reversed(body.response.output):
        if getattr(o, "type", None) == "message" and getattr(o, "role", None) == "assistant":
            content = getattr(o, "content", None)
            if isinstance(content, list):
                texts: list[str] = []
                for c in content:
                    t = getattr(c, "text", None)
                    if isinstance(t, str):
                        texts.append(t)
                return "\n".join(texts).strip()
            elif isinstance(content, str):
                return content.strip()
            break
    return ""


# ---------------------------------------------------------------------------
# Field comparison engine
# ---------------------------------------------------------------------------

def _is_semantic_path(path: str, semantic_fields: list[str]) -> bool:
    """Check whether *path* matches any of the configured semantic field patterns.

    Array indices in the concrete path are stripped before comparison so that
    ``"restaurants.0.items.1.customizations"`` matches the pattern
    ``"restaurants.items.customizations"``.
    """
    # Remove numeric path segments (array indices).
    normalized = ".".join(seg for seg in path.split(".") if not seg.isdigit())
    for pattern in semantic_fields:
        if normalized == pattern or normalized.endswith("." + pattern):
            return True
    return False


def _numbers_close(a: float, b: float, tol: float) -> bool:
    denom = max(abs(a), abs(b), 1e-12)
    return abs(a - b) <= tol * denom


def _compare_values(
    expected: Any,
    predicted: Any,
    path: str,
    semantic_fields: list[str],
    numeric_tolerance: float,
    array_order_insensitive: bool,
) -> list[FieldMatchDetail]:
    """Recursively compare two values and return per-field match details."""
    details: list[FieldMatchDetail] = []

    # If this path is a semantic field, defer to the LLM judge.
    if _is_semantic_path(path, semantic_fields):
        details.append(FieldMatchDetail(
            path=path, expected=expected, predicted=predicted,
            match=False,  # placeholder; will be resolved by judge
            method="semantic",
        ))
        return details

    # --- None / missing ---
    if predicted is None and expected is not None:
        details.append(FieldMatchDetail(
            path=path, expected=expected, predicted=predicted,
            match=False, method="missing",
        ))
        return details

    # --- Dicts ---
    if isinstance(expected, dict) and isinstance(predicted, dict):
        all_keys = set(expected.keys()) | set(predicted.keys())
        for key in sorted(all_keys):
            child_path = f"{path}.{key}" if path else key
            exp_val = expected.get(key)
            pred_val = predicted.get(key)
            if key not in predicted:
                details.append(FieldMatchDetail(
                    path=child_path, expected=exp_val, predicted=None,
                    match=False, method="missing",
                ))
            elif key not in expected:
                # Extra key in prediction – flag but don't fail.
                details.append(FieldMatchDetail(
                    path=child_path, expected=None, predicted=pred_val,
                    match=True, method="exact",  # extra keys are tolerated
                ))
            else:
                details.extend(_compare_values(
                    exp_val, pred_val, child_path,
                    semantic_fields, numeric_tolerance, array_order_insensitive,
                ))
        return details

    # --- Lists ---
    if isinstance(expected, list) and isinstance(predicted, list):
        if len(expected) != len(predicted):
            details.append(FieldMatchDetail(
                path=path, expected=f"len={len(expected)}", predicted=f"len={len(predicted)}",
                match=False, method="exact",
            ))
            return details

        if array_order_insensitive:
            # Best-effort unordered matching: greedily match expected to predicted.
            used: set[int] = set()
            for i, exp_elem in enumerate(expected):
                best_j: Optional[int] = None
                for j, pred_elem in enumerate(predicted):
                    if j in used:
                        continue
                    trial = _compare_values(
                        exp_elem, pred_elem, f"{path}.{i}",
                        semantic_fields, numeric_tolerance, array_order_insensitive,
                    )
                    if all(d.match or d.method == "semantic" for d in trial):
                        best_j = j
                        details.extend(trial)
                        break
                if best_j is not None:
                    used.add(best_j)
                else:
                    # No match found – compare with same-index element for error detail.
                    details.extend(_compare_values(
                        exp_elem, predicted[i] if i < len(predicted) else None,
                        f"{path}.{i}",
                        semantic_fields, numeric_tolerance, array_order_insensitive,
                    ))
        else:
            for i, (exp_elem, pred_elem) in enumerate(zip(expected, predicted)):
                details.extend(_compare_values(
                    exp_elem, pred_elem, f"{path}.{i}",
                    semantic_fields, numeric_tolerance, array_order_insensitive,
                ))
        return details

    # --- Numbers ---
    if isinstance(expected, (int, float)) and isinstance(predicted, (int, float)):
        ok = _numbers_close(float(expected), float(predicted), numeric_tolerance)
        details.append(FieldMatchDetail(
            path=path, expected=expected, predicted=predicted,
            match=ok, method="numeric",
        ))
        return details

    # --- Booleans ---
    if isinstance(expected, bool) and isinstance(predicted, bool):
        details.append(FieldMatchDetail(
            path=path, expected=expected, predicted=predicted,
            match=expected == predicted, method="exact",
        ))
        return details

    # --- Strings / other scalars ---
    exp_str = str(expected).strip()
    pred_str = str(predicted).strip()
    # Try numeric comparison for string-encoded numbers.
    try:
        exp_num = float(exp_str)
        pred_num = float(pred_str)
        if not (math.isnan(exp_num) or math.isnan(pred_num)):
            ok = _numbers_close(exp_num, pred_num, numeric_tolerance)
            details.append(FieldMatchDetail(
                path=path, expected=expected, predicted=predicted,
                match=ok, method="numeric",
            ))
            return details
    except (ValueError, TypeError):
        pass

    details.append(FieldMatchDetail(
        path=path, expected=expected, predicted=predicted,
        match=(exp_str == pred_str), method="exact",
    ))
    return details


# ---------------------------------------------------------------------------
# Main server
# ---------------------------------------------------------------------------

class ToolCallJudgeResourcesServer(SimpleResourcesServer):
    config: ToolCallJudgeResourcesServerConfig

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        if self.config.judge_endpoint_max_concurrency is not None:
            self._judge_semaphore: Any = asyncio.Semaphore(
                value=self.config.judge_endpoint_max_concurrency,
            )
        else:
            self._judge_semaphore = nullcontext()

        with open(self.config.judge_prompt_template_fpath, "r") as f:
            self._judge_prompt_template = f.read().strip()

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        return app

    # ---- verify entry point -----------------------------------------------

    async def verify(self, body: ToolCallJudgeVerifyRequest) -> ToolCallJudgeVerifyResponse:
        cfg = self.config
        expected_raw = body.expected_answer or ""
        generated_text = _extract_last_assistant_text(body)

        # Shared response kwargs.
        base_payload = body.model_dump()
        base_payload.pop("expected_answer", None)

        def _make_response(**kw: Any) -> ToolCallJudgeVerifyResponse:
            return ToolCallJudgeVerifyResponse(
                **base_payload,
                expected_answer=expected_raw,
                model_output=generated_text,
                **kw,
            )

        # -- Stage 1: Extract tool call from model output -------------------
        pred_call = _extract_tool_call(generated_text)
        if pred_call is None:
            return _make_response(
                reward=0.0,
                failure_reason=FailureCode.TOOL_CALL_EXTRACTION_FAILED,
            )

        pred_name = pred_call.get("name")
        pred_args = pred_call.get("arguments", {})
        if isinstance(pred_args, str):
            try:
                pred_args = json.loads(pred_args)
            except json.JSONDecodeError:
                return _make_response(
                    reward=0.0,
                    extracted_name=pred_name,
                    failure_reason=FailureCode.TOOL_CALL_EXTRACTION_FAILED,
                )

        # Parse expected answer.
        try:
            expected_call = json.loads(expected_raw) if isinstance(expected_raw, str) else expected_raw
        except json.JSONDecodeError:
            return _make_response(
                reward=0.0,
                extracted_name=pred_name,
                extracted_arguments=pred_args,
                failure_reason=FailureCode.TOOL_CALL_EXTRACTION_FAILED,
            )

        exp_name = expected_call.get("name")
        exp_args = expected_call.get("arguments", {})

        # -- Stage 2: Function name check -----------------------------------
        if pred_name != exp_name:
            return _make_response(
                reward=0.0,
                extracted_name=pred_name,
                extracted_arguments=pred_args,
                failure_reason=FailureCode.FUNCTION_NAME_MISMATCH,
            )

        # -- Stage 3: Schema validation (optional) --------------------------
        schema_passed = True
        if cfg.tool_schema is not None:
            try:
                from openapi_schema_validator import validate as validate_schema
                validate_schema(pred_args, cfg.tool_schema)
            except Exception:
                schema_passed = False

        if not schema_passed:
            return _make_response(
                reward=0.0,
                extracted_name=pred_name,
                extracted_arguments=pred_args,
                schema_check_passed=False,
                failure_reason=FailureCode.SCHEMA_VALIDATION_FAILED,
            )

        # -- Stage 4: Field-level comparison --------------------------------
        details = _compare_values(
            exp_args, pred_args, "",
            cfg.semantic_fields, cfg.numeric_tolerance, cfg.array_order_insensitive,
        )

        exact_details = [d for d in details if d.method != "semantic"]
        semantic_details = [d for d in details if d.method == "semantic"]

        exact_passed = all(d.match for d in exact_details)
        if not exact_passed:
            return _make_response(
                reward=0.0,
                extracted_name=pred_name,
                extracted_arguments=pred_args,
                schema_check_passed=schema_passed,
                field_match_details=details,
                exact_fields_passed=False,
                failure_reason=FailureCode.FIELD_MATCH_FAILED,
            )

        # -- Stage 5: LLM judge for semantic fields -------------------------
        judge_evaluations: list[JudgeEvaluation] = []
        semantic_passed = True

        if semantic_details and cfg.judge_model_server is not None:
            for sd in semantic_details:
                is_equal, judge_eval = await self._generate_judge_evaluation(
                    field_path=sd.path,
                    expected_value=str(sd.expected),
                    predicted_value=str(sd.predicted),
                )
                judge_evaluations.append(judge_eval)
                sd.match = is_equal

                if is_equal and cfg.check_twice_swap:
                    is_equal_swap, judge_eval_swap = await self._generate_judge_evaluation(
                        field_path=sd.path,
                        expected_value=str(sd.predicted),
                        predicted_value=str(sd.expected),
                    )
                    judge_evaluations.append(judge_eval_swap)
                    if not is_equal_swap:
                        sd.match = False

            semantic_passed = all(d.match for d in semantic_details)
        elif semantic_details:
            # No judge configured – fall back to exact string comparison.
            for sd in semantic_details:
                sd.match = str(sd.expected).strip() == str(sd.predicted).strip()
                sd.method = "exact"
            semantic_passed = all(d.match for d in semantic_details)

        if not semantic_passed:
            return _make_response(
                reward=0.0,
                extracted_name=pred_name,
                extracted_arguments=pred_args,
                schema_check_passed=schema_passed,
                field_match_details=details,
                exact_fields_passed=True,
                semantic_fields_passed=False,
                failure_reason=FailureCode.SEMANTIC_CHECK_FAILED,
                judge_evaluations=judge_evaluations,
            )

        # All stages passed.
        return _make_response(
            reward=1.0,
            extracted_name=pred_name,
            extracted_arguments=pred_args,
            schema_check_passed=schema_passed,
            field_match_details=details,
            exact_fields_passed=True,
            semantic_fields_passed=True,
            failure_reason=FailureCode.NONE,
            judge_evaluations=judge_evaluations,
        )

    # ---- LLM judge --------------------------------------------------------

    async def _generate_judge_evaluation(
        self,
        *,
        field_path: str,
        expected_value: str,
        predicted_value: str,
    ) -> tuple[bool, JudgeEvaluation]:
        cfg = self.config
        assert cfg.judge_model_server is not None
        assert cfg.judge_responses_create_params is not None

        equal_label = cfg.judge_equal_label
        not_equal_label = cfg.judge_not_equal_label

        responses_create_params = cfg.judge_responses_create_params.model_copy(deep=True)
        user_prompt = self._judge_prompt_template.format(
            field_path=field_path,
            expected_value=expected_value,
            predicted_value=predicted_value,
        )
        responses_create_params.input = [
            NeMoGymEasyInputMessage(role="user", content=user_prompt),
        ]

        async with self._judge_semaphore:
            try:
                response = await self.server_client.post(
                    server_name=cfg.judge_model_server.name,
                    url_path="/v1/responses",
                    json=responses_create_params,
                )
                judge_response = NeMoGymResponse.model_validate(
                    await get_response_json(response),
                )
            except Exception as e:
                print(
                    f"DEBUG: ToolCallJudgeResourcesServer: judge HTTP POST error: "
                    f"{type(e).__name__} {e}",
                    flush=True,
                )
                raise

        eval_record = JudgeEvaluation(
            responses_create_params=responses_create_params,
            response=judge_response,
            verdict_label=None,
        )

        try:
            last_output = judge_response.output[-1]
            if getattr(last_output, "type", None) != "message":
                return False, eval_record
            last_content = last_output.content[-1]
            text = getattr(last_content, "text", "")
        except Exception:
            return False, eval_record

        eq_pos = text.find(equal_label)
        neq_pos = text.find(not_equal_label)

        if eq_pos < 0 and neq_pos < 0:
            return False, eval_record
        if eq_pos >= 0 and (neq_pos < 0 or eq_pos < neq_pos):
            eval_record.verdict_label = equal_label
            return True, eval_record

        eval_record.verdict_label = not_equal_label
        return False, eval_record


if __name__ == "__main__":
    ToolCallJudgeResourcesServer.run_webserver()
