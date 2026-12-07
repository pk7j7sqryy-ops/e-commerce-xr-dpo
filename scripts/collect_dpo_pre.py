"""DPO 前五项专项评估 —— 采集脚本（证据回放，只采集校验前决策，不判分）。

职责边界
--------
- 复用 ai_service 的 build_agent() 装配，独立 ainvoke。
- 证据回放：工具不查生产库、不写 agent_tool_calls，用评测集 evidence 固定返回。
- 校验前决策：ainvoke 后取 state['structured_response']，不调用 Validator.validate()，
  因此拿到的是「第一次、唯一一次、校验前」的终态决策。
- 本脚本只负责「采集」，产出原始决策 JSON；判分与指标聚合在 score_dpo_pre.py。

输出结构（每样本）
------------------
{
  "sample_id": ...,
  "expected_types": [...],     # 原样带过来，供评分脚本用
  "expect_handoff": bool,      # 原样带过来，供评分脚本用
  "actual_reply_type": "ANSWER|CLARIFY|DECLINE|REQUEST_HANDOFF|null",
  "text": ...,
  "handoff_summary": ...,
  "error": ...                 # 仅异常时存在
}

运行
----
    cd /Users/sunqiyu/AiLLM/document/all_project/all_project/12_pj/e-commerce-xr/ai-service
    .venv/bin/python train/scripts/collect_dpo_pre.py \
        --testset ../other/测评/testset_dpo_pre_v2.json \
        --out train/data/eval/dpo_pre_v2_raw.json

依赖：ai-service 的 venv（含 langchain / pydantic / httpx 等），且能 import ai_service。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

# 让脚本能从 ai-service 目录 import ai_service（脚本在 ai-service/train/scripts 下）。
# 注意：生产 uvicorn 以 ai_service 目录为工作目录启动，sys.path 里同时有
#   - ai-service 根目录（import ai_service.xxx）
#   - ai-service/ai_service 目录（import common.xxx，如 agent.py:11 的 from common.settings）
# 这里把两者都加进 sys.path，对齐生产的 import 环境。
# 目录关系：脚本在 ai-service/train/scripts/ 下
#   parents[0] = ai-service/train/scripts
#   parents[1] = ai-service/train
#   parents[2] = ai-service              ← ai_service 包所在目录
#   parents[3] = 项目根
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_AI_SERVICE_ROOT = Path(__file__).resolve().parents[2]
_AI_SERVICE_PKG = _AI_SERVICE_ROOT / "ai_service"
_INPUT_DATA = _AI_SERVICE_ROOT / "train" / "data"
for _p in (_AI_SERVICE_ROOT, _AI_SERVICE_PKG):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


# —— 证据回放注入点 ——
# 工具函数体里最终都会调用 EcommerceClient.get_json()（业务工具）或
# knowledge_service.search()（知识库工具）。按样本注册期望返回，monkeypatch 掉，
# 使工具返回固定证据，不查库、不写 agent_tool_calls。
_REPLAY_CTX: dict[str, Any] = {}


class _ReplayClient:
    """替代 EcommerceClient 的回放客户端。"""

    def __init__(self, access_token: str):
        self.access_token = access_token

    async def get_json(self, resource_path: str, query_params: dict[str, Any] | None = None) -> Any:
        return _replay_result()


def _replay_result() -> dict[str, Any]:
    """按当前样本的 evidence 生成 ToolResult 的 dict（满足 ToolResult.model_validate）。

    data 放 evidence.result（裸业务数据）。无 evidence 时返回失败，引导模型走
    DECLINE/CLARIFY 路径而不是编造数据。
    """
    ev = _REPLAY_CTX.get("evidence")
    if ev:
        return {
            "success": True,
            "code": "TOOL_CALL_SUCCESS",
            "message": "ok",
            "data": ev.get("result"),
        }
    return {
        "success": False,
        "code": "TOOL_CALL_FAILED",
        "message": "回放上下文无可用证据",
        "data": None,
    }


def _install_replay() -> None:
    """安装回放：替换 EcommerceClient.get_json、KnowledgeService.search，
    并把 ToolExecutor._save_tool_call 置为 no-op，彻底离线、不写 agent_tool_calls。"""
    from ai_service.infrastructure.client import EcommerceClient
    from ai_service.app.services.knowledge import KnowledgeService
    from ai_service.agent.harness.tools.executor import ToolExecutor
    from ai_service.agent.harness.middleware.capture import CaptureModelCallMiddleware

    EcommerceClient.get_json = _ReplayClient.get_json  # type: ignore[method-assign]

    async def _replay_search(self) -> Any:
        return _replay_result()

    KnowledgeService.search = _replay_search  # type: ignore[method-assign]

    async def _noop(*args: Any, **kwargs: Any) -> None:
        return None

    # 工具调用落库：置 no-op，不写 agent_tool_calls
    ToolExecutor._save_tool_call = _noop  # type: ignore[method-assign]
    # 模型调用落库：置 no-op，不写 agent_model_calls（否则会因 eval- 前缀 trace_id
    # 在 agent_traces 表不存在而触发外键约束错误，且污染生产库）
    CaptureModelCallMiddleware._save_call = staticmethod(_noop)  # type: ignore[method-assign]


def _build_input_messages(user_input: str) -> list[Any]:
    """单轮无历史，直接构造 [HumanMessage(user_input)]。"""
    from langchain_core.messages import HumanMessage

    return [HumanMessage(content=user_input)]


async def _collect_one(sample: dict[str, Any], agent: Any) -> dict[str, Any]:
    """对单个样本 ainvoke，取校验前 structured_response，产出原始采集记录。"""
    from ai_service.agent.harness.run.context import AgentRuntimeContext

    _REPLAY_CTX["evidence"] = sample.get("evidence")

    trace_id = f"eval-{sample.get('sample_id')}"
    runtime_context = AgentRuntimeContext(
        access_token=sample.get("test_account", "eval"),
        trace_id=trace_id,
    )
    messages = _build_input_messages(sample["user_input"])

    # 只 ainvoke，不 validate —— 校验前终态决策
    state = await agent.ainvoke(
        {"messages": messages, "active_skill_code": None},
        context=runtime_context,
        config={"recursion_limit": 16},
    )
    # print(state)

    structured = state.get("structured_response")
    reply_type: str | None = None
    text: str | None = None
    handoff_summary: str | None = None
    if structured is not None:
        if hasattr(structured, "reply_type"):  # AgentOutput（pydantic）
            reply_type = getattr(structured.reply_type, "value", structured.reply_type)
            text = structured.text
            handoff_summary = structured.handoff_summary
        elif isinstance(structured, dict):
            reply_type = structured.get("reply_type")
            text = structured.get("text")
            handoff_summary = structured.get("handoff_summary")

    return {
        "sample_id": sample.get("sample_id"),
        "expected_types": sample.get("expected_types", []),
        "expect_handoff": sample.get("expect_handoff", False),
        "actual_reply_type": reply_type,
        "text": text,
        "handoff_summary": handoff_summary,
    }


async def _main(testset_path: Path, out_path: Path) -> None:
    testset = json.loads(testset_path.read_text(encoding="utf-8"))
    samples: list[dict[str, Any]] = testset.get("samples", [])
    meta: dict[str, Any] = testset.get("_meta", {})

    _install_replay()

    from ai_service.agent.agent import build_agent

    agent = build_agent()

    results: list[dict[str, Any]] = []
    for sample in samples:
        try:
            r = await _collect_one(sample, agent)
        except Exception as exc:  # noqa: BLE001 单题失败不影响整体
            r = {
                "sample_id": sample.get("sample_id"),
                "expected_types": sample.get("expected_types", []),
                "expect_handoff": sample.get("expect_handoff", False),
                "actual_reply_type": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
        results.append(r)
        print(f"[{sample.get('sample_id')}] -> {r.get('actual_reply_type')}")

    payload = {
        "_meta": meta,
        "samples": results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n已采集 {len(results)} 条，写入 {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="DPO 前专项评估采集（证据回放 + 校验前决策）")
    parser.add_argument(
        "--testset",
        default=str(_INPUT_DATA / "test" / "dpo_pre_eval_100.json"),
        help="评测集 JSON 路径（默认跑单样本示例冒烟；跑完整集传 other/测评/testset_dpo_pre_v2.json）",
    )
    parser.add_argument(
        "--out",
        default=str(_INPUT_DATA / "test" / "dpo_pre_eval_100_output.json"),
        help="原始采集结果输出 JSON 路径",
    )
    args = parser.parse_args()

    asyncio.run(_main(Path(args.testset).resolve(), Path(args.out).resolve()))


if __name__ == "__main__":
    main()
