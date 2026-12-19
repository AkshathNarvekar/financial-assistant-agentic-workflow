"""Force LLM output into a Pydantic schema, or fail loudly.

The single most important defence in the system. An LLM that returns almost-JSON
with a stray markdown fence, a trailing comma, or a probability of 1.4 must never
reach a downstream agent. Everything here is about turning "probably fine" into
"validated or raised".
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from mirofish.core.exceptions import SchemaViolation

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_TRAILING_COMMA = re.compile(r",(\s*[}\]])")


def strip_fences(text: str) -> str:
    """Pull JSON out of a markdown code fence if the model wrapped it."""
    m = _FENCE.search(text)
    return m.group(1).strip() if m else text.strip()


def extract_json_object(text: str) -> str:
    """Find the outermost balanced {...} or [...] block.

    Models like to prefix JSON with "Here is the analysis:". Rather than
    rejecting that outright, locate the actual payload by brace matching.
    """
    text = strip_fences(text)
    start = min(
        (i for i in (text.find("{"), text.find("[")) if i != -1),
        default=-1,
    )
    if start == -1:
        return text

    opener = text[start]
    closer = "}" if opener == "{" else "]"
    depth = 0
    in_string = False
    escape = False

    for i in range(start, len(text)):
        ch = text[i]
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return text[start:]


def repair_json(raw: str) -> str:
    """Conservative fixes for the three failure modes we actually observe."""
    s = extract_json_object(raw)
    s = _TRAILING_COMMA.sub(r"\1", s)          # trailing commas
    s = s.replace("“", '"').replace("”", '"')  # smart quotes
    s = re.sub(r"\bNaN\b", "null", s)
    s = re.sub(r"\b(Infinity|-Infinity)\b", "null", s)
    return s


def parse_into(raw: str, schema: type[T]) -> T:
    """Parse `raw` into `schema`, attempting repair once before giving up."""
    candidates = [raw, repair_json(raw)]
    last_error: Exception | None = None

    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_error = exc
            continue
        if isinstance(data, list):
            # Some models return a bare list when the schema wraps one field.
            fields = list(schema.model_fields)
            if len(fields) == 1:
                data = {fields[0]: data}
        try:
            return schema.model_validate(data)
        except ValidationError as exc:
            last_error = exc
            continue

    raise SchemaViolation(
        schema.__name__,
        str(last_error)[:600] if last_error else "unparseable",
        raw=raw[:1500],
    )


def schema_instructions(schema: type[BaseModel]) -> str:
    """Human-plus-machine readable schema block appended to every prompt."""
    js = schema.model_json_schema()
    return (
        "Return ONLY a single JSON object conforming exactly to this JSON Schema.\n"
        "No markdown fences, no commentary before or after.\n\n"
        f"{json.dumps(js, indent=2)}"
    )


def repair_prompt(schema: type[BaseModel], raw: str, error: str) -> str:
    """Second-chance prompt: show the model its own mistake."""
    return (
        "Your previous response did not satisfy the required JSON Schema.\n\n"
        f"Validation error:\n{error[:800]}\n\n"
        f"Your previous response:\n{raw[:1500]}\n\n"
        f"{schema_instructions(schema)}\n\n"
        "Return the corrected JSON object now, and nothing else."
    )


def to_gemini_schema(schema: type[BaseModel]) -> dict[str, Any]:
    """Convert a Pydantic JSON schema into Gemini's response_schema dialect.

    Gemini rejects $ref/$defs and several JSON Schema keywords, so definitions
    are inlined and unsupported keys dropped.
    """
    js = schema.model_json_schema()
    defs = js.pop("$defs", {})

    allowed = {
        "type", "format", "description", "nullable", "enum",
        "items", "properties", "required",
    }

    def resolve(node: Any) -> Any:
        if isinstance(node, list):
            return [resolve(n) for n in node]
        if not isinstance(node, dict):
            return node

        if "$ref" in node:
            ref = node["$ref"].split("/")[-1]
            return resolve(defs.get(ref, {"type": "string"}))

        # anyOf is how Pydantic encodes Optional[...]; take the non-null branch.
        if "anyOf" in node:
            branches = [b for b in node["anyOf"] if b.get("type") != "null"]
            resolved = resolve(branches[0]) if branches else {"type": "string"}
            if isinstance(resolved, dict):
                resolved["nullable"] = True
            return resolved

        out: dict[str, Any] = {}
        for key, value in node.items():
            if key not in allowed:
                continue
            if key == "properties" and isinstance(value, dict):
                # `properties` maps field NAMES to schemas. Recursing into it as
                # if it were itself a schema would drop every field, since field
                # names are not JSON Schema keywords.
                out[key] = {name: resolve(sub) for name, sub in value.items()}
            elif key == "items":
                out[key] = resolve(value)
            else:
                out[key] = value

        if out.get("type") == "object" and "properties" not in out:
            # An object with no declared properties (e.g. dict[str, X]);
            # Gemini rejects these, so degrade to a string.
            out["type"] = "string"
        return out

    return resolve(js)
