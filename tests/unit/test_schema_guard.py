"""Schema guard - repairing and rejecting LLM output.

Every case here is a real failure mode observed from language models asked to
return JSON: markdown fences, preamble text, trailing commas, smart quotes, NaN.
"""

from __future__ import annotations

import pytest
from pydantic import BaseModel, Field

from mirofish.core.exceptions import SchemaViolation
from mirofish.llm.schema_guard import (
    extract_json_object,
    parse_into,
    repair_json,
    schema_instructions,
    strip_fences,
    to_gemini_schema,
)


class Sample(BaseModel):
    name: str
    score: float = Field(ge=0.0, le=1.0)
    tags: list[str] = Field(default_factory=list)


class Wrapper(BaseModel):
    items: list[str]


class TestFences:
    def test_strips_json_fence(self):
        assert strip_fences('```json\n{"a": 1}\n```') == '{"a": 1}'

    def test_strips_bare_fence(self):
        assert strip_fences('```\n{"a": 1}\n```') == '{"a": 1}'

    def test_passes_through_plain_json(self):
        assert strip_fences('{"a": 1}') == '{"a": 1}'


class TestExtraction:
    def test_ignores_preamble(self):
        raw = 'Here is the analysis you asked for:\n{"a": 1, "b": 2}\nHope that helps!'
        assert extract_json_object(raw) == '{"a": 1, "b": 2}'

    def test_handles_nested_objects(self):
        raw = 'text {"a": {"b": {"c": 1}}} more text'
        assert extract_json_object(raw) == '{"a": {"b": {"c": 1}}}'

    def test_ignores_braces_inside_strings(self):
        raw = '{"note": "a } brace in a string", "n": 1}'
        assert extract_json_object(raw) == raw

    def test_handles_arrays(self):
        assert extract_json_object('prefix [1, 2, 3] suffix') == "[1, 2, 3]"


class TestRepair:
    def test_removes_trailing_comma(self):
        assert "1,}" not in repair_json('{"a": 1,}')

    def test_replaces_smart_quotes(self):
        assert "“" not in repair_json('{“a”: 1}')

    def test_nan_becomes_null(self):
        assert "NaN" not in repair_json('{"a": NaN}')


class TestParseInto:
    def test_parses_clean_json(self):
        result = parse_into('{"name": "x", "score": 0.5}', Sample)
        assert result.name == "x"

    def test_parses_fenced_json(self):
        result = parse_into('```json\n{"name": "x", "score": 0.5}\n```', Sample)
        assert result.score == 0.5

    def test_repairs_trailing_comma(self):
        result = parse_into('{"name": "x", "score": 0.5,}', Sample)
        assert result.name == "x"

    def test_rejects_out_of_range_value(self):
        # An LLM returning score=1.4 must fail, not be silently clipped.
        with pytest.raises(SchemaViolation):
            parse_into('{"name": "x", "score": 1.4}', Sample)

    def test_rejects_unparseable(self):
        with pytest.raises(SchemaViolation):
            parse_into("this is not json at all", Sample)

    def test_wraps_bare_list_for_single_field_schema(self):
        result = parse_into('["a", "b"]', Wrapper)
        assert result.items == ["a", "b"]

    def test_violation_carries_raw_output(self):
        with pytest.raises(SchemaViolation) as exc:
            parse_into("garbage", Sample)
        assert exc.value.raw is not None


class TestSchemaInstructions:
    def test_includes_field_names(self):
        text = schema_instructions(Sample)
        assert "score" in text and "JSON Schema" in text


class TestGeminiSchema:
    def test_strips_refs(self):
        class Nested(BaseModel):
            inner: Sample

        out = to_gemini_schema(Nested)
        assert "$defs" not in out
        assert "$ref" not in str(out)

    def test_optional_becomes_nullable(self):
        class WithOptional(BaseModel):
            maybe: str | None = None

        out = to_gemini_schema(WithOptional)
        assert out["properties"]["maybe"].get("nullable") is True
