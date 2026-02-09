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

"""Utilities for robust field-by-field verification with per-field fallback.

Use :func:`verify_fields` when a verifier needs to check multiple independent
aspects of a response (e.g. format, correctness, style) and a crash in one
check should not discard results from the others.

Typical usage inside a resource server ``verify()`` method::

    results = verify_fields(
        fields={
            "accuracy": lambda: check_accuracy(response, expected),
            "format":   lambda: check_format(response),
            "style":    lambda: check_style(response),
        },
        fallback_reward=0.0,
    )

    per_field_rewards = {name: r.reward for name, r in results.items()}
    overall = aggregate_rewards(results, mode="mean")
"""

import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, Literal, Optional

logger = logging.getLogger(__name__)


@dataclass
class FieldVerificationResult:
    """Result of verifying a single field/aspect of a response."""

    reward: float
    error: Optional[str] = None
    fallback_used: bool = False
    metadata: Dict = field(default_factory=dict)


def verify_field(
    fn: Callable[[], float],
    *,
    fallback_reward: float = 0.0,
    field_name: str = "",
) -> FieldVerificationResult:
    """Run a single verification function with fallback on crash.

    Args:
        fn: A callable that returns a reward float (0.0-1.0).
        fallback_reward: Reward to assign if *fn* raises.
        field_name: Human-readable name used in log messages.

    Returns:
        A :class:`FieldVerificationResult`.
    """
    try:
        reward = fn()
        return FieldVerificationResult(reward=reward)
    except Exception as e:
        logger.warning(
            "Verifier for field %r crashed with %s: %s. Using fallback reward=%s",
            field_name,
            type(e).__name__,
            e,
            fallback_reward,
        )
        return FieldVerificationResult(
            reward=fallback_reward,
            error=f"{type(e).__name__}: {e}",
            fallback_used=True,
        )


def verify_fields(
    fields: Dict[str, Callable[[], float]],
    *,
    fallback_reward: float = 0.0,
) -> Dict[str, FieldVerificationResult]:
    """Run multiple independent verification checks with per-field fallback.

    Each callable in *fields* is executed independently.  If one crashes the
    others still produce a reward.

    Args:
        fields: Mapping of ``field_name -> callable`` where each callable
            returns a reward ``float``.
        fallback_reward: Default reward assigned when a callable raises.

    Returns:
        Dict mapping each field name to its :class:`FieldVerificationResult`.
    """
    results: Dict[str, FieldVerificationResult] = {}
    for name, fn in fields.items():
        results[name] = verify_field(fn, fallback_reward=fallback_reward, field_name=name)
    return results


def aggregate_rewards(
    results: Dict[str, FieldVerificationResult],
    *,
    mode: Literal["mean", "min", "binary"] = "mean",
    weights: Optional[Dict[str, float]] = None,
) -> float:
    """Combine per-field rewards into a single scalar.

    Args:
        results: Output of :func:`verify_fields`.
        mode:
            ``"mean"``   – (weighted) average of rewards.
            ``"min"``    – minimum reward across fields (strictest).
            ``"binary"`` – 1.0 only if *all* fields are > 0.5, else 0.0.
        weights: Optional per-field weights for ``"mean"`` mode.  Fields
            missing from *weights* default to 1.0.

    Returns:
        Aggregated reward as a float.
    """
    if not results:
        return 0.0

    rewards = {name: r.reward for name, r in results.items()}

    if mode == "min":
        return min(rewards.values())

    if mode == "binary":
        return 1.0 if all(r > 0.5 for r in rewards.values()) else 0.0

    # mode == "mean" (possibly weighted)
    if weights is None:
        return sum(rewards.values()) / len(rewards)

    total_weight = 0.0
    weighted_sum = 0.0
    for name, reward in rewards.items():
        w = weights.get(name, 1.0)
        weighted_sum += reward * w
        total_weight += w
    return weighted_sum / total_weight if total_weight > 0 else 0.0
