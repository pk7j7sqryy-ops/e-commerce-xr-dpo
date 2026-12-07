"""DPO 终态调用采集：复用 Agent，通过 ainvoke 采集可审核的回复候选。

本脚本不自动生成 chosen/rejected 标签。每条有效记录保存：最终模型调用的
messages、该次调用可见的 tools_snapshot、模型结构化终态回复 output_message。
采集的正常终态回复是候选，需经审核后才能作为 chosen 或 rejected。

运行（在 ai-service 目录）：
    .venv/bin/python train/scripts/collect_dpo_train.py \
        --testset train/data/test/dpo_pre_eval_100.json \
        --out train/data/train/dpo_terminal_candidates.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

_AI_SERVICE_ROOT = Path(__file__).resolve().parents[2]
_AI_SERVICE_PKG = _AI_SERVICE_ROOT / "ai_service"
_TRAIN_DIR = _AI_SERVICE_ROOT / "train"
for _path in (_AI_SERVICE_ROOT, _AI_SERVICE_PKG):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

_REPLAY_CTX: dict[str, Any] = {}
_CAPTURED_CALLS: dict[str, list[dict[str, Any]]] = {}


class _ReplayClient:
    def __init__(self, access_token: str):
        self.access_token = access_token

    async def get_json(self, resource_path: str, query_params: dict[str, Any] | None = None) -> Any:
        return _replay_tool_result(resource_path, query_params)


def _replay_tool_result(resource_path: str, query_params: dict[str, Any] | None) -> dict[str, Any]:
    evidence = _REPLAY_CTX.get("evidence")
    if not evidence:
        return {"success": False, "code": "TOOL_CALL_FAILED", "message": "回放上下文无可用证据", "data": None}
    expected_tool = evidence.get("tool_name")
    expected_args = evidence.get("arguments") or {}
    actual_tool = _REPLAY_CTX.get("tool_name")
    actual_args = _REPLAY_CTX.get("actual_args") or query_params or {}
    if actual_tool != expected_tool or any(actual_args.get(k) != v for k, v in expected_args.items()):
        return {"success": False, "code": "REPLAY_MISMATCH", "message": "工具名或参数与评测证据不匹配", "data": None}
    return {"success": True, "code": "TOOL_CALL_SUCCESS", "message": "ok", "data": evidence.get("result")}


def _install_capture_and_replay() -> None:
    from ai_service.infrastructure.client import EcommerceClient
    from ai_service.app.services.knowledge import KnowledgeService
    from ai_service.agent.harness.tools.executor import ToolExecutor
    from ai_service.agent.harness.middleware.capture import CaptureModelCallMiddleware

    original_get_json = EcommerceClient.get_json

    async def replay_get_json(self: Any, resource_path: str, query_params: dict[str, Any] | None = None) -> Any:
        path = resource_path or ""
        tool_name = _REPLAY_CTX.get("tool_name")
        # Only map the known read-only endpoints used by the evaluation evidence.
        endpoint_map = {
            "/orders": "list_orders",
        }
        actual_args = dict(query_params or {})
        if path.endswith("/logistics"):
            tool_name = "get_logistics"
            actual_args.setdefault("order_id", path.split("/")[-2])
        elif path.startswith("/orders/"):
            tool_name = "get_order"
            actual_args.setdefault("order_id", path.rsplit("/", 1)[-1])
        elif path.startswith("/products/"):
            tool_name = "get_product"
            actual_args.setdefault("product_id", path.rsplit("/", 1)[-1])
        elif path == "/products":
            tool_name = "search_products"
        elif path in endpoint_map:
            tool_name = endpoint_map[path]
        _REPLAY_CTX["tool_name"] = tool_name
        _REPLAY_CTX["actual_args"] = actual_args
        return _replay_tool_result(resource_path, actual_args)

    EcommerceClient.get_json = replay_get_json  # type: ignore[method-assign]

    async def replay_search(self: Any, *args: Any, **kwargs: Any) -> Any:
        evidence = _REPLAY_CTX.get("evidence")
        if not evidence or evidence.get("tool_name") != "search_knowledge":
            return {"success": False, "code": "REPLAY_MISMATCH", "message": "知识库证据不匹配", "data": None}
        return {"success": True, "code": "TOOL_CALL_SUCCESS", "message": "ok", "data": evidence.get("result")}

    KnowledgeService.search = replay_search  # type: ignore[method-assign]

    async def capture_save_call(**kwargs: Any) -> None:
        trace_id = kwargs.get("trace_id")
        if trace_id:
            _CAPTURED_CALLS.setdefault(trace_id, []).append(kwargs)

    async def noop(*args: Any, **kwargs: Any) -> None:
        return None

    CaptureModelCallMiddleware._save_call = staticmethod(capture_save_call)  # type: ignore[method-assign]
    ToolExecutor._save_tool_call = noop  # type: ignore[method-assign]


def _message_to_openai(message: Any) -> dict[str, Any]:
    from ai_service.agent.harness.middleware.capture import _message_to_dict

    raw = _message_to_dict(message)
    result = {"role": raw.get("role"), "content": raw.get("content")}
    calls = raw.get("tool_calls") or []
    if calls:
        result["tool_calls"] = [
            {
                "id": call.get("id"),
                "type": "function",
                "function": {
                    "name": call.get("name"),
                    "arguments": json.dumps(call.get("args") or {}, ensure_ascii=False),
                },
            }
            for call in calls
        ]
    if raw.get("tool_call_id") is not None:
        result["tool_call_id"] = raw["tool_call_id"]
    return result


def _normalize_tools(tools: list[Any]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for tool in tools or []:
        if isinstance(tool, dict) and "function" in tool:
            normalized.append(tool)
            continue
        if isinstance(tool, dict):
            name = tool.get("name")
            description = tool.get("description", "")
            parameters = tool.get("parameters", {})
        else:
            name = getattr(tool, "name", None)
            description = getattr(tool, "description", "")
            schema = getattr(tool, "args_schema", None)
            if schema is not None and hasattr(schema, "model_json_schema"):
                parameters = schema.model_json_schema()
            else:
                parameters = {"type": "object", "properties": getattr(tool, "args", {}) or {}}
        normalized.append({
            "type": "function",
            "function": {"name": name, "description": description, "parameters": parameters},
        })
    return normalized


def _terminal_output(structured: Any) -> dict[str, Any] | None:
    if structured is None:
        return None
    if hasattr(structured, "model_dump"):
        payload = structured.model_dump(mode="json")
    elif isinstance(structured, dict):
        payload = structured
    else:
        return None
    return {"role": "assistant", "content": json.dumps(payload, ensure_ascii=False)}


async def _collect_one(sample: dict[str, Any], agent: Any) -> dict[str, Any]:
    from langchain_core.messages import HumanMessage
    from ai_service.agent.harness.run.context import AgentRuntimeContext

    sample_id = str(sample["sample_id"])
    trace_id = f"dpo-train-{sample_id}"
    _REPLAY_CTX.clear()
    _REPLAY_CTX.update({"evidence": sample.get("evidence"), "tool_name": None})
    _CAPTURED_CALLS[trace_id] = []
    state = await agent.ainvoke(
        {"messages": [HumanMessage(content=sample["user_input"])], "active_skill_code": None},
        context=AgentRuntimeContext(access_token=sample.get("test_account", "eval"), trace_id=trace_id),
        config={"recursion_limit": 16},
    )

    calls = _CAPTURED_CALLS.get(trace_id, [])
    terminal = next((call for call in reversed(calls) if call.get("output_message") is not None), None)
    structured_response = state.get("structured_response")
    output_message = _terminal_output(structured_response)
    if terminal is None or output_message is None:
        raise RuntimeError("未采集到有效终态调用或结构化回复；该样本不写入候选 JSONL")
    if hasattr(structured_response, "reply_type"):
        reply_type = getattr(structured_response.reply_type, "value", structured_response.reply_type)
    else:
        reply_type = structured_response.get("reply_type")
    if reply_type is None:
        raise RuntimeError("结构化终态回复缺少 reply_type；该样本不写入候选 JSONL")

    captured_messages = terminal.get("messages_input") or []
    messages: list[dict[str, Any]] = []
    for message in captured_messages:
        item = {"role": message.get("role"), "content": message.get("content")}
        if message.get("tool_calls"):
            item["tool_calls"] = [
                {
                    "id": call.get("id"),
                    "type": "function",
                    "function": {
                        "name": call.get("name"),
                        "arguments": json.dumps(call.get("args") or {}, ensure_ascii=False),
                    },
                }
                for call in message["tool_calls"]
            ]
        if message.get("tool_call_id") is not None:
            item["tool_call_id"] = message["tool_call_id"]
        messages.append(item)
    return {
        "source_trace_id": trace_id,
        "source_call_id": f"{trace_id}:call:{len(calls) - 1}",
        "sample_id": sample_id,
        "expected_types": sample.get("expected_types", []),
        "expect_handoff": sample.get("expect_handoff", False),
        "messages": messages,
        "tools_snapshot": _normalize_tools(terminal.get("tools_snapshot") or []),
        "output_message": output_message,
        "reply_type": reply_type,
        "candidate_status": "needs_review",
    }


async def _run(testset_path: Path, output_path: Path) -> None:
    from ai_service.agent.agent import build_agent

    testset = json.loads(testset_path.read_text(encoding="utf-8"))
    samples = testset.get("samples", [])
    _install_capture_and_replay()
    agent = build_agent()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    succeeded = failed = 0
    with output_path.open("w", encoding="utf-8") as stream:
        for sample in samples:
            try:
                record = await _collect_one(sample, agent)
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                succeeded += 1
                print(f"[{sample.get('sample_id')}] candidate captured")
            except Exception as exc:  # one sample failure should not stop the batch
                failed += 1
                print(f"[{sample.get('sample_id')}] skipped: {type(exc).__name__}: {exc}")
    print(f"完成：成功采集 {succeeded} 条，失败/跳过 {failed} 条；输出 {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="DPO 终态调用候选采集（JSONL）")
    parser.add_argument("--testset", default=str(_TRAIN_DIR / "data" / "train" / "dpo_train_seed_100.json"))
    parser.add_argument("--out", default=str(_TRAIN_DIR / "data" / "train" / "dpo_train_seed_100-result.jsonl"))
    args = parser.parse_args()
    asyncio.run(_run(Path(args.testset).resolve(), Path(args.out).resolve()))


if __name__ == "__main__":
    main()
