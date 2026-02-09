# Description

Resource server for verifying structured tool-call generation in RLVR. Evaluates whether a model correctly extracts parameters from natural language and produces a valid tool call with the right function name and arguments.

The verification pipeline combines programmatic checks with an LLM-as-judge fallback:

1. **Tool-call extraction**: Parse `<tool_call>{...}</tool_call>` or raw JSON from model output
2. **Function name check**: Exact match against expected function name
3. **Schema validation**: Optional validation against a JSON schema for the tool's arguments
4. **Field-level matching**: Recursive comparison of all argument fields
   - IDs, numbers, booleans, enums → exact / numeric match (programmatic, deterministic)
   - Free-text fields (customizations, notes, descriptions) → LLM judge (semantic comparison)
5. **LLM judge**: Invoked only for fields listed in `semantic_fields` config; all other fields are checked programmatically

## Key design principle

~80% of fields in a typical tool call are structured (IDs, numbers, addresses, flags) and can be verified deterministically at zero cost. The LLM judge is reserved for the ~20% of fields where the user's intent can be expressed in many equivalent ways.

## Configuration

Key config options in `configs/tool_call_judge.yaml`:

- `semantic_fields`: Dot-notation paths for fields requiring semantic comparison (e.g., `"restaurants.items.customizations"`)
- `numeric_tolerance`: Relative tolerance for numeric comparisons (default: 0.01)
- `array_order_insensitive`: Whether arrays are compared as sets (default: false)
- `tool_schema`: Optional JSON schema for argument validation
- `check_twice_swap`: Run judge twice with swapped order to detect positional bias

## Example usage

### Running servers

```bash
config_paths="resources_servers/tool_call_judge/configs/tool_call_judge.yaml,\
responses_api_models/openai_model/configs/openai_model.yaml"

ng_run "+config_paths=[$config_paths]"
```

### Collecting rollouts

```bash
ng_collect_rollouts +agent_name=tool_call_judge_simple_agent \
    +input_jsonl_fpath=resources_servers/tool_call_judge/data/example.jsonl \
    +output_jsonl_fpath=resources_servers/tool_call_judge/example_rollouts.jsonl
```

## Expected data format

Each sample should include:
- `responses_create_params`: The prompt with system + user messages
- `expected_answer`: JSON string with `{"name": "function_name", "arguments": {...}}`

## Failure codes

| Code | Stage | Description |
|------|-------|-------------|
| `TOOL_CALL_EXTRACTION_FAILED` | 1 | Model output is not parseable as a tool call |
| `FUNCTION_NAME_MISMATCH` | 2 | Predicted function name differs from expected |
| `SCHEMA_VALIDATION_FAILED` | 3 | Arguments don't conform to the tool's JSON schema |
| `FIELD_MATCH_FAILED` | 4 | One or more exact/numeric fields don't match |
| `SEMANTIC_CHECK_FAILED` | 5 | LLM judge determined semantic fields are not equivalent |

# Licensing information

Code: Apache 2.0

## Dependencies

- nemo_gym: Apache 2.0
- openapi-schema-validator: BSD-3-Clause (optional, for schema validation)
