# Agent Verifiers Architecture Research

## Question
How are verifiers built for multi-step agent scenarios? LLM-based or programmatic?

## Summary

NeMo Gym implements **three verification approaches**:

### 1. Programmatic Verifiers (primary for multi-step agents)

Most verifiers are purely programmatic with no LLM calls:

| Verifier | Method |
|---|---|
| `mcqa` | Regex patterns (`\boxed{}`, `Answer:`) |
| `code_gen` | Unit test execution via Ray |
| `math_formal_lean` | Lean4 proof compilation |
| `instruction_following` | Rule-based checks (length, format, keywords) |
| `google_search` | Exact string matching |
| `example_multi_step` | Tool call sequence parsing + JSON validation |

### 2. LLM Judges (for semantic equivalence)

Used when exact matching is impossible:

- `equivalence_llm_judge` — calls LLM with configurable prompt templates
- `terminus_judge` — multi-stage: JSON parsing → schema → string similarity → LLM judge fallback
- `swerl_llm_judge` — SWE-RL evaluation
- Support for `check_twice_swap` — positional bias detection (swaps A/B order and re-verifies)

### 3. Hybrid Approach (most common for complex tasks)

Example from `math_with_judge`:

```python
# 1. Fast programmatic check first
library_reward, extracted_answer = self._verify_answer_with_library(expected, generated)
if library_reward > 0.5:
    return library_reward  # Good enough — skip LLM

# 2. If uncertain — fallback to LLM judge
judge_reward = await self._verify_answer_with_judge(question, expected, generated)
return judge_reward
```

## Multi-Step Agent Verification

Key file: `resources_servers/example_multi_step/app.py`

For multi-step tasks, the verifier is **programmatic**. It analyzes the **entire tool-calling sequence**, not just final text:

```python
async def verify(self, body):
    expected = body.expected_synonym_values

    # Extract result from tool call sequence
    actual = []
    for output in reversed(body.response.output):
        if output.type == "function_call" and output.name == "extract_synonym_values":
            actual = json.loads(output.arguments)["synonym_values"]
            break

    accuracy = expected == actual
    set_overlap = len(set(actual) & set(expected)) / len(expected)
    return ExampleMultiStepVerifyResponse(reward=float(accuracy), ...)
```

Response structure for multi-step contains the full trace:
```
output: [function_call → function_call_output → function_call → ... → message]
```

## Multi-Turn Self-Correction (math_formal_lean)

Separate pattern — **iterative verification with feedback**:

```
Generation 1 → Compile → Error? → needs_correction=True + error_feedback
  → Generation 2 (with feedback) → Compile → Success? → reward=1.0
```

## Design Patterns

### Common Interface
All verifiers implement `async verify(body) -> BaseVerifyResponse` with `reward: float`.

### Answer Extraction Pipeline
1. **Extract** text from response (regex, code blocks, boxed content)
2. **Normalize** (lowercase, whitespace, LaTeX stripping)
3. **Compare** (exact match, substring, mathematical equivalence)
4. **Score** (binary 0/1 or continuous)

### Async Architecture
All verifiers use FastAPI with async/await, semaphore-based concurrency limiting for judge calls.

## Conclusion

| Aspect | Approach |
|---|---|
| **Multi-step agents** | Primarily **programmatic** — tool call sequence parsing, argument checking, JSON validation |
| **Math/text** | **Hybrid**: programmatic check + LLM judge fallback |
| **Code** | **Programmatic**: test execution |
| **Formal proofs** | **Programmatic**: compilation + multi-turn correction |

LLM judges are only used where **semantic equivalence** is needed. For multi-step agent scenarios, **deterministic programmatic verifiers** are preferred as they are faster, cheaper, and reproducible.

## Key Files

- `nemo_gym/base_resources_server.py` — Base classes
- `resources_servers/example_multi_step/app.py` — Multi-step verification
- `resources_servers/math_with_judge/app.py` — Hybrid verification
- `resources_servers/equivalence_llm_judge/app.py` — LLM judge
- `resources_servers/terminus_judge/app.py` — Complex hybrid judge
- `resources_servers/math_formal_lean/app.py` — Self-correction verification
- `docs/about/concepts/task-verification.md` — Verification concepts docs
- `docs/environment-tutorials/llm-as-judge.md` — LLM judge tutorial
- `docs/environment-tutorials/multi-step.md` — Multi-step guide
