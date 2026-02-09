# Programmatic Verifiers vs. LLM-as-Judge in RLVR: Comparative Analysis

**Status:** Draft
**Context:** NeMo Gym resource servers implement multiple verification strategies for RLVR reward signals

## Summary

This document analyzes the trade-offs between programmatic (rule-based) verifiers and LLM-as-judge approaches for computing rewards in Reinforcement Learning from Verifiable Rewards (RLVR), using evidence from the NeMo Gym codebase.

## 1. Verification Strategies in NeMo Gym

The codebase implements four resource servers spanning a spectrum from purely programmatic to LLM-dependent:

| Server | Strategy | Code |
|--------|----------|------|
| `swerl_llm_judge` | Purely programmatic (regex + string match) | `resources_servers/swerl_llm_judge/app.py` |
| `math_with_judge` | Hybrid: library-first, LLM fallback | `resources_servers/math_with_judge/app.py` |
| `terminus_judge` | Hybrid: schema + string similarity, LLM fallback | `resources_servers/terminus_judge/app.py` |
| `equivalence_llm_judge` | LLM-primary with programmatic guardrails | `resources_servers/equivalence_llm_judge/app.py` |

## 2. Programmatic Verifiers: Strengths

### 2.1 Determinism and Reproducibility

Programmatic verifiers produce identical outputs for identical inputs. The SWE judge (`swerl_llm_judge/app.py:142-168`) extracts a letter from `<solution>` tags and compares it to a gold label. This is fully deterministic — repeated verification of the same rollout always yields the same reward.

In contrast, LLM judges are stochastic. Even with temperature=0, different inference backends, quantization levels, or batching strategies can produce different verdicts. This introduces noise into the reward signal that the RL optimizer must contend with.

### 2.2 Computational Cost and Latency

Programmatic checks are orders of magnitude cheaper. The math library verifier (`math_with_judge/app.py:175-208`) runs HuggingFace's Math-Verify locally with no network calls. The terminus judge's `command_similarity()` function (`terminus_judge/app.py:74-103`) uses Python's `SequenceMatcher` — a single CPU-bound operation.

LLM judge calls require a full inference pass through a model server. The codebase reflects this cost awareness:
- Both `equivalence_llm_judge` and `terminus_judge` enforce concurrency limits (`judge_endpoint_max_concurrency: 64`) to avoid overwhelming the judge model server.
- The math server skips the LLM judge entirely when the library verifier succeeds (`math_with_judge/app.py:157`): `if library_reward > 0.5: return` — avoiding the judge call for the majority of clearly correct/incorrect answers.

### 2.3 No Reward Hacking Surface via Judge Manipulation

A critical concern for RLVR is that the policy model might learn to produce outputs that fool the judge rather than solve the task. Programmatic verifiers have a fixed, transparent decision boundary. The SWE judge checks `pred_choice == gold` — there is no way to game this beyond actually producing the correct letter.

LLM judges are susceptible to sycophancy, verbosity bias, and positional bias. The codebase explicitly mitigates positional bias with `check_twice_swap` (`equivalence_llm_judge/app.py:81`) — running the judge twice with swapped answer order. The need for this mitigation is itself evidence of the problem.

### 2.4 Failure Mode Transparency

When a programmatic verifier fails, the failure mode is inspectable. The terminus judge tracks explicit `FailureCode` enums (`terminus_judge/app.py:48-58`): `JSON_PARSING_FAILED`, `SCHEMA_CHECK_FAILED`, `TASK_COMPLETE_CHECK_FAILED`, etc. Each stage of the verification pipeline is observable.

LLM judge failures are opaque. When the judge output doesn't contain `[[A=B]]` or `[[A!=B]]`, the code defaults to "not equal" (`math_with_judge/app.py:264-288`). The comment at line 264 acknowledges this: *"for all the cases in which the response from the LLM judge does not conform to the expected format, the judge's evaluation is treated as if the answers are not equal. This may not be ideal."*

## 3. LLM-as-Judge: Strengths

### 3.1 Semantic Equivalence Beyond Syntactic Matching

Programmatic verifiers struggle with semantic equivalence. The expression `x^2 + 2x + 1` and `(x+1)^2` are mathematically identical but syntactically different. While the Math-Verify library handles many such cases, it cannot cover all equivalences.

The math judge's prompt (`math_with_judge/app.py:77-86`) explicitly instructs: *"Consider the mathematical equivalence of the AI assistants' answers above all other considerations. If the problem requests special formatting instructions, you may disregard any formatting considerations."* This semantic flexibility is difficult to replicate programmatically.

### 3.2 Handling Open-Ended and Subjective Tasks

For tasks without a single canonical answer — open-domain QA, knowledge questions, free-form explanations — programmatic verification is infeasible. The `equivalence_llm_judge` exists precisely for this reason: its configurable prompt template (`judge_prompt_template_fpath`) can be adapted to different task semantics.

The per-record regex system (`equivalence_llm_judge/app.py:86-109`) reflects the tension: even when using an LLM judge, the codebase tries to narrow the comparison scope programmatically first, using regex extraction before sending to the judge.

### 3.3 Adaptability Without Code Changes

Changing programmatic verification logic requires code modifications, testing, and deployment. LLM judge behavior can be altered by changing the prompt template or swapping the judge model. This is valuable during rapid experimentation.

## 4. Hybrid Approaches: The Pragmatic Middle Ground

The strongest evidence from the codebase is that **hybrid approaches dominate in practice**. Neither pure programmatic nor pure LLM-as-judge is used alone in the most complex verification scenarios.

### 4.1 Math: Library-First, Judge-Fallback

The math server (`math_with_judge/app.py:147-163`) implements a clear priority:

```
1. Try Math-Verify library (programmatic, deterministic, free)
2. If library says correct → return 1.0, skip judge
3. If library says incorrect AND judge enabled → invoke LLM judge
4. Judge gets the final say on ambiguous cases
```

This captures most correct answers cheaply and deterministically, while using the LLM only for edge cases where the library's symbolic comparison fails. The `should_use_judge` config flag allows disabling the fallback entirely.

### 4.2 Terminus: Multi-Stage Pipeline

The terminus judge (`terminus_judge/app.py:219-336`) implements the most elaborate pipeline:

```
1. Parse JSON (programmatic) — reject malformed outputs
2. Validate schema (programmatic) — reject structurally invalid outputs
3. Check task completion flags (programmatic) — reject incomplete tasks
4. Compute string similarity (programmatic) — accept if above threshold
5. Only if similarity is below threshold → invoke LLM judge
```

Each programmatic stage filters out clearly incorrect outputs before the expensive LLM call. The LLM judge handles only the genuinely ambiguous cases where command sequences differ textually but may be functionally equivalent.

## 5. Reliability Comparison

| Dimension | Programmatic | LLM Judge | Hybrid |
|-----------|-------------|-----------|--------|
| **Determinism** | Full | None (stochastic) | Mostly deterministic |
| **False negative rate** | Higher (strict matching) | Lower (semantic understanding) | Lowest |
| **False positive rate** | Near zero | Non-trivial (sycophancy, bias) | Low |
| **Cost per verification** | ~0 | 1 LLM inference call (or 2 with swap) | Amortized: low |
| **Reward hacking risk** | Minimal | Present (policy may learn to fool judge) | Reduced |
| **Domain coverage** | Narrow (needs structured answers) | Broad (any text comparison) | Broad |
| **Reproducibility** | Perfect | Depends on inference setup | High for most cases |
| **Debugging** | Transparent | Opaque | Transparent for early stages |

## 6. Conclusions

**Programmatic verifiers are more reliable when applicable.** They provide deterministic, cheap, transparent reward signals with no reward-hacking surface. For domains with well-defined answer formats (math expressions, structured outputs, multiple choice), they should be the primary verification method.

**LLM judges are necessary but should be used judiciously.** They fill the gap where programmatic methods fail — semantic equivalence, open-ended tasks, ambiguous formats. However, they introduce noise, cost, latency, and potential reward hacking vectors.

**The NeMo Gym codebase strongly favors hybrid designs.** The pattern is consistent: use programmatic checks as the primary filter (cheap, deterministic, reliable), and invoke the LLM judge only for cases that programmatic methods cannot resolve. This minimizes the LLM judge's influence on the reward distribution while retaining its semantic understanding capabilities.

### Practical Recommendations

1. **Default to programmatic verification** for any task with structured, extractable answers.
2. **Use LLM judges as fallback**, not primary, verifiers — following the math server pattern.
3. **Always implement positional bias mitigation** (`check_twice_swap`) when using LLM judges.
4. **Track failure codes** to understand where programmatic checks fail and judge calls are triggered.
5. **Consider partial credit** (`reward_if_full_generation_succeeds: 0.5`) for cases where the regex extraction fails but full-generation comparison succeeds — rather than binary 0/1 from the judge.
6. **Monitor judge agreement rate** across swap orders — a low agreement rate indicates the judge is unreliable for that task domain.
