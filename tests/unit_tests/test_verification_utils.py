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
import pytest

from nemo_gym.verification_utils import (
    FieldVerificationResult,
    aggregate_rewards,
    verify_field,
    verify_fields,
)


class TestVerifyField:
    def test_successful_verification(self):
        result = verify_field(lambda: 1.0, field_name="test")
        assert result.reward == 1.0
        assert result.error is None
        assert result.fallback_used is False

    def test_fallback_on_exception(self):
        def crashing_verifier():
            raise ValueError("verifier exploded")

        result = verify_field(crashing_verifier, fallback_reward=0.0, field_name="broken")
        assert result.reward == 0.0
        assert result.fallback_used is True
        assert "ValueError" in result.error

    def test_custom_fallback_reward(self):
        result = verify_field(
            lambda: (_ for _ in ()).throw(RuntimeError("boom")),
            fallback_reward=0.5,
            field_name="partial",
        )
        assert result.reward == 0.5
        assert result.fallback_used is True


class TestVerifyFields:
    def test_all_succeed(self):
        results = verify_fields(
            {
                "accuracy": lambda: 1.0,
                "format": lambda: 0.8,
            }
        )
        assert results["accuracy"].reward == 1.0
        assert results["format"].reward == 0.8
        assert not any(r.fallback_used for r in results.values())

    def test_partial_crash(self):
        """One field crashes, the other still produces its real reward."""

        def bad_check():
            raise RuntimeError("segfault in C extension")

        results = verify_fields(
            {
                "accuracy": lambda: 1.0,
                "format": bad_check,
                "style": lambda: 0.7,
            },
            fallback_reward=0.0,
        )
        assert results["accuracy"].reward == 1.0
        assert results["accuracy"].fallback_used is False

        assert results["format"].reward == 0.0
        assert results["format"].fallback_used is True
        assert "RuntimeError" in results["format"].error

        assert results["style"].reward == 0.7
        assert results["style"].fallback_used is False

    def test_all_crash(self):
        results = verify_fields(
            {
                "a": lambda: 1 / 0,
                "b": lambda: [][99],
            },
            fallback_reward=0.0,
        )
        assert all(r.fallback_used for r in results.values())
        assert all(r.reward == 0.0 for r in results.values())

    def test_empty_fields(self):
        results = verify_fields({})
        assert results == {}


class TestAggregateRewards:
    def _make_results(self, rewards):
        return {name: FieldVerificationResult(reward=r) for name, r in rewards.items()}

    def test_mean(self):
        results = self._make_results({"a": 1.0, "b": 0.5})
        assert aggregate_rewards(results, mode="mean") == pytest.approx(0.75)

    def test_min(self):
        results = self._make_results({"a": 1.0, "b": 0.3, "c": 0.8})
        assert aggregate_rewards(results, mode="min") == pytest.approx(0.3)

    def test_binary_all_pass(self):
        results = self._make_results({"a": 1.0, "b": 0.6})
        assert aggregate_rewards(results, mode="binary") == 1.0

    def test_binary_one_fails(self):
        results = self._make_results({"a": 1.0, "b": 0.4})
        assert aggregate_rewards(results, mode="binary") == 0.0

    def test_weighted_mean(self):
        results = self._make_results({"accuracy": 1.0, "style": 0.0})
        score = aggregate_rewards(results, mode="mean", weights={"accuracy": 3.0, "style": 1.0})
        assert score == pytest.approx(0.75)

    def test_empty(self):
        assert aggregate_rewards({}) == 0.0
