"""工具 schema 的构造、清洗与规范化（方案 §7.4）。

**两套 schema 分离**（设计文档要求，§7.13 落点）：

- ``llm_schema``：给模型看。只保留 ``name / description / parameters``；
  描述 ≤120 字并附 1 个最小示例。
- ``strict_schema``：由 :func:`to_strict_schema` 生成 —— 所有 object 的属性**全部**
  ``required``、``additionalProperties:false``、去掉 DeepSeek strict 不支持的
  ``minLength / maxLength / minItems / maxItems``。

另外本模块提供**两框架共用的归一化器** :func:`normalize_key_value_pairs`：
strict 形态下「问句→释义」映射被表达成 ``[{key,value}]`` 数组（strict 不支持
``additionalProperties:{schema}``），运行时统一转回 dict 再做「键集合与问句完全
一致」校验（§20.4）。
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

__all__ = [
    "UNSUPPORTED_STRICT_KEYWORDS",
    "LLM_DESCRIPTION_LIMIT",
    "canonical_json",
    "fingerprint",
    "fingerprint_key",
    "normalize_key_value_pairs",
    "to_strict_schema",
    "build_llm_description",
    "build_llm_parameters",
    "schema_summary",
]


#: DeepSeek strict 不支持、必须从 strict schema 里删掉的关键字（§7.4）。
UNSUPPORTED_STRICT_KEYWORDS: tuple[str, ...] = (
    "minLength",
    "maxLength",
    "minItems",
    "maxItems",
)

#: ``llm_schema`` 的描述字数上限（§7.4：描述 ≤120 字）。
LLM_DESCRIPTION_LIMIT = 120


# ------------------------------------------------------------------ 规范化 / 指纹


def canonical_json(obj: Any) -> str:
    """规范化 JSON 文本（键排序），用于算指纹。

    口径与 ``miniagent.agents.loop.canonical_args`` **一致**（同样式
    ``ensure_ascii=False, sort_keys=True, default=str``），两侧的指纹才能互相对照。
    """
    try:
        return json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):  # pragma: no cover - 极端参数
        return str(obj)


def fingerprint(name: str, args: Mapping[str, Any]) -> str:
    """工具调用指纹 = ``sha1(name + canonical_json(args))``（方案 §7.4）。"""
    return hashlib.sha1((name + canonical_json(args)).encode("utf-8")).hexdigest()


def fingerprint_key(name: str, canonical_args: str) -> str:
    """指纹计数的键（``fingerprint_hits`` 用同一套键，保证两端口径一致）。"""
    return f"{name}\x1f{canonical_args}"


def normalize_key_value_pairs(value: Any) -> dict[str, str]:
    """把「``{key:value}`` 映射」或「``[{key,value}]`` 数组」统一转成 dict。

    这是**两框架共用的归一化器**（§20.4）：LLM-facing 形态是 dict，strict 形态是
    ``[{key,value}]`` 数组，运行时先归一化再做键集合校验。
    """
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return {str(k): "" if v is None else str(v) for k, v in value.items()}
    out: dict[str, str] = {}
    for item in value:
        if isinstance(item, Mapping):
            if "key" in item:
                out[str(item["key"])] = "" if item.get("value") is None else str(item["value"])
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            out[str(item[0])] = str(item[1])
    return out


# ------------------------------------------------------------------ strict schema


def _resolve_ref(node: Mapping[str, Any], defs: Mapping[str, Any], seen: frozenset[str]) -> dict[str, Any]:
    """把 ``{"$ref": "#/$defs/X"}`` 就地展开（strict 形态要求自包含）。"""
    ref = node.get("$ref")
    if not isinstance(ref, str) or not ref.startswith("#/$defs/"):
        return dict(node)
    name = ref[len("#/$defs/") :]
    if name in seen:  # 循环保护：退化成空 object
        return {"type": "object", "additionalProperties": False}
    target = defs.get(name)
    if not isinstance(target, Mapping):
        return dict(node)
    merged = _resolve_ref(target, defs, seen | {name})
    extra = {k: v for k, v in node.items() if k != "$ref"}
    merged.update(extra)
    return merged


def _walk_strict(node: Any, defs: Mapping[str, Any], seen: frozenset[str]) -> Any:
    if isinstance(node, (list, tuple)):
        return [_walk_strict(x, defs, seen) for x in node]
    if not isinstance(node, Mapping):
        return node

    node = _resolve_ref(node, defs, seen)

    # 纯映射对象（只有 additionalProperties、没有 properties）→
    # strict 不支持 ``additionalProperties:{schema}``，改写成 ``[{key,value}]`` 数组。
    if (
        node.get("type") == "object"
        and "properties" not in node
        and isinstance(node.get("additionalProperties"), Mapping)
    ):
        value_schema = _walk_strict(node["additionalProperties"], defs, seen)
        array_node: dict[str, Any] = {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"key": {"type": "string"}, "value": value_schema},
                "required": ["key", "value"],
                "additionalProperties": False,
            },
        }
        if "description" in node:
            array_node["description"] = node["description"]
        return array_node

    out: dict[str, Any] = {}
    for key, value in node.items():
        if key in UNSUPPORTED_STRICT_KEYWORDS:
            continue
        if key == "required" or key == "additionalProperties":
            continue  # 稍后按 strict 规则重算
        if key == "properties":
            out[key] = {pk: _walk_strict(pv, defs, seen) for pk, pv in value.items()}
        elif key in ("items", "additionalItems"):
            out[key] = _walk_strict(value, defs, seen)
        elif key in ("anyOf", "oneOf", "allOf"):
            out[key] = _walk_strict(value, defs, seen)
        else:
            out[key] = value

    if out.get("type") == "object":
        props = out.get("properties")
        if isinstance(props, Mapping):
            out["required"] = list(props.keys())
        else:
            out["required"] = []
        out["additionalProperties"] = False
    return out


def to_strict_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """把一份 JSON Schema 转成 DeepSeek strict 形态（§7.4）。

    规则：

    1. ``$defs`` 内的 ``$ref`` 就地展开（strict 要求自包含）；
    2. 每个 object 的属性**全部** ``required``；
    3. 每个 object 的 ``additionalProperties`` 置为 ``false``；
    4. 去掉 ``minLength / maxLength / minItems / maxItems``；
    5. 纯映射对象（``additionalProperties:{schema}``）改写成 ``[{key,value}]`` 数组。
    """
    if not isinstance(schema, Mapping):
        raise TypeError("schema 必须是 dict")
    defs = schema.get("$defs") or {}
    if not isinstance(defs, Mapping):
        defs = {}
    out = _walk_strict(dict(schema), defs, frozenset())
    if isinstance(out, dict):
        out.pop("$defs", None)
    return out


# ------------------------------------------------------------------ llm schema


def build_llm_description(
    desc: str,
    example: Mapping[str, Any] | None = None,
    *,
    limit: int = LLM_DESCRIPTION_LIMIT,
) -> str:
    """拼 ``llm_schema`` 的描述：正文 + 1 个最小示例，总长 ≤ ``limit`` 字。

    示例以 ``例：{...}`` 形式附在描述尾部；正文过长时先截正文，保证整串不超限。
    """
    text = (desc or "").strip()
    suffix = ""
    if example is not None:
        suffix = "例：" + json.dumps(example, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if suffix and len(text) + len(suffix) > limit:
        keep = max(0, limit - len(suffix) - 1)
        text = text[:keep].rstrip() + ("…" if keep > 0 else "")
    out = (text + suffix) if suffix else text
    return out[:limit]


def _strip_titles(node: Any) -> Any:
    """去掉 pydantic 生成的 ``title``（纯噪声，白占 token）。"""
    if isinstance(node, (list, tuple)):
        return [_strip_titles(x) for x in node]
    if not isinstance(node, Mapping):
        return node
    return {k: _strip_titles(v) for k, v in node.items() if k != "title"}


def _walk_llm(node: Any, defs: Mapping[str, Any], seen: frozenset[str]) -> Any:
    """LLM-facing 形态：只展开 ``$ref``、去掉 strict 不支持的关键字，其余原样保留。

    特别注意**不**动 ``required`` / ``additionalProperties``：LLM-facing 形态要保留
    「可选字段」与「``{type:object, additionalProperties:{type:string}}`` 映射」，
    与 §20.4 的四份 schema 文件形态一致。
    """
    if isinstance(node, (list, tuple)):
        return [_walk_llm(x, defs, seen) for x in node]
    if not isinstance(node, Mapping):
        return node
    node = _resolve_ref(node, defs, seen)
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key in UNSUPPORTED_STRICT_KEYWORDS or key == "$defs":
            continue
        if key == "properties":
            out[key] = {pk: _walk_llm(pv, defs, seen) for pk, pv in value.items()}
        elif key in ("items", "additionalProperties", "additionalItems"):
            out[key] = _walk_llm(value, defs, seen) if isinstance(value, Mapping) else value
        elif key in ("anyOf", "oneOf", "allOf"):
            out[key] = _walk_llm(value, defs, seen)
        else:
            out[key] = value
    return out


def build_llm_parameters(schema: Mapping[str, Any]) -> dict[str, Any]:
    """由 pydantic 的 ``model_json_schema()`` 得到精简的 LLM-facing parameters。"""
    defs = schema.get("$defs") or {}
    if not isinstance(defs, Mapping):
        defs = {}
    out = _walk_llm(dict(schema), defs, frozenset())
    if not isinstance(out, dict):
        return {}
    out.pop("$defs", None)
    return _strip_titles(out)


def schema_summary(model: Any) -> str:
    """给 ``ARG_SCHEMA_ERROR`` 用的 schema 摘要：必填字段与类型。"""
    try:
        sch = model.model_json_schema()
    except Exception:  # pragma: no cover - pydantic 结构异常时的兜底
        return "(无法生成 schema 摘要)"
    props = sch.get("properties") or {}
    required = list(sch.get("required") or [])
    parts: list[str] = []
    for name, prop in props.items():
        if not isinstance(prop, Mapping):
            parts.append(f"{name}: ?")
            continue
        if "enum" in prop:
            kind = f"{prop.get('type', 'string')}({'|'.join(str(x) for x in prop['enum'])})"
        elif "type" in prop:
            kind = str(prop["type"])
        else:
            kind = "object"
        parts.append(f"{name}: {kind}")
    head = ("必填=" + ", ".join(required) + "; ") if required else ""
    return head + "; ".join(parts)
