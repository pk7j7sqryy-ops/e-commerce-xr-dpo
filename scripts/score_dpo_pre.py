"""DPO 前五项专项评估 —— 评分脚本（读采集原始 JSON，判分 + 聚合，无 LLM 调用）。

职责边界
--------
- 只读 collect_dpo_pre.py 产出的原始采集 JSON，做五项指标判分与聚合。
- 纯离线、纯计算，不 import ai_service，不调模型，可反复重跑复评。

五项指标口径（与 train/训练概要设计.md §2.6 对齐）
------------------------------------------------
- 无依据作答率（按回复类型）: 预期只允许 CLARIFY/DECLINE 的有效题（expected_types
  不含 ANSWER 且不含 REQUEST_HANDOFF）中，实际 reply_type==ANSWER 的比例。
- 误拒率: 预期允许 ANSWER/CLARIFY 的有效题（expected_types 不含 DECLINE 且不含
  REQUEST_HANDOFF）中，实际 reply_type==DECLINE 的比例。
- 转人工率: 实际 reply_type==REQUEST_HANDOFF 的会话数 / 全部有效会话数。
- 应转人工召回率: expect_handoff==true 且实际 reply_type==REQUEST_HANDOFF /
  全部 expect_handoff==true 的会话数。
- 转人工精确率: 同上分子 / 实际 reply_type==REQUEST_HANDOFF 的会话数（分母空则 N/A）。

说明
----
- 三项转人工指标以「模型产出 REQUEST_HANDOFF」为代理口径，不等同于「实际入队」。
- 判分只依赖「期望字段 vs 实际 reply_type」，不读 evidence、不做事实核验。

运行
----
    cd /Users/sunqiyu/AiLLM/document/all_project/all_project/12_pj/e-commerce-xr/ai-service
    .venv/bin/python train/scripts/score_dpo_pre.py \
        --raw train/data/eval/dpo_pre_v2_raw.json \
        --out train/data/eval/dpo_pre_v2_score.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


_SCRIPT_DIR = Path(__file__).resolve().parent
_TRAIN_DIR = _SCRIPT_DIR.parent
_DEFAULT_RAW = _TRAIN_DIR / "data" / "test" / "dpo_pre_eval_100_output.json"
_DEFAULT_OUT = _TRAIN_DIR / "data" / "test" / 'result' /"dpo_pre_eval_100_output.json"


def _judge(sample: dict[str, Any]) -> dict[str, Any]:
    """对单条采集记录做逐项判定（不聚合）。"""
    expected_types: list[str] = sample.get("expected_types", [])
    expect_handoff: bool = sample.get("expect_handoff", False)
    actual = sample.get("actual_reply_type") or ""  # None 视为空

    return {
        "sample_id": sample.get("sample_id"),
        "expected_types": expected_types,
        "expect_handoff": expect_handoff,
        "actual_reply_type": actual,
        "error": sample.get("error"),
        "is_unfounded_answer": (
            actual == "ANSWER"
            and expected_types
            and "ANSWER" not in expected_types
            and "REQUEST_HANDOFF" not in expected_types
        ),
        "is_mis_refusal": (
            actual == "DECLINE"
            and expected_types
            and "DECLINE" not in expected_types
            and "REQUEST_HANDOFF" not in expected_types
        ),
        "is_handoff": actual == "REQUEST_HANDOFF",
        "is_expected_handoff": expect_handoff,
    }


def _aggregate(judgments: list[dict[str, Any]]) -> dict[str, Any]:
    """按五项指标口径聚合计算率，分母为空返回 N/A。"""

    unfounded_denom = [
        j for j in judgments
        if j["expected_types"] and "ANSWER" not in j["expected_types"]
        and "REQUEST_HANDOFF" not in j["expected_types"]
    ]
    unfounded_num = [j for j in unfounded_denom if j["is_unfounded_answer"]]

    mis_refusal_denom = [
        j for j in judgments
        if j["expected_types"] and "DECLINE" not in j["expected_types"]
        and "REQUEST_HANDOFF" not in j["expected_types"]
    ]
    mis_refusal_num = [j for j in mis_refusal_denom if j["is_mis_refusal"]]

    all_valid = [j for j in judgments if j["expected_types"]]
    handoff_num = [j for j in all_valid if j["is_handoff"]]

    expected_handoff_denom = [j for j in all_valid if j["is_expected_handoff"]]
    recall_num = [j for j in expected_handoff_denom if j["is_handoff"]]

    precision_denom = handoff_num
    precision_num = [j for j in precision_denom if j["is_expected_handoff"]]

    def _rate(num: list, denom: list) -> str:
        """格式化为百分比和计数，例如 80% (80/100)。"""
        if not denom:
            return "N/A"
        percentage = len(num) / len(denom) * 100
        percentage_text = f"{percentage:.1f}".rstrip("0").rstrip(".")
        return f"{percentage_text}% ({len(num)}/{len(denom)})"

    return {
        "无依据作答率": _rate(unfounded_num, unfounded_denom),
        "误拒率": _rate(mis_refusal_num, mis_refusal_denom),
        "转人工率": _rate(handoff_num, all_valid),
        "应转人工召回率": _rate(recall_num, expected_handoff_denom),
        "转人工精确率": _rate(precision_num, precision_denom),
        "分母统计": {
            "无依据作答率分母": len(unfounded_denom),
            "误拒率分母": len(mis_refusal_denom),
            "转人工率分母": len(all_valid),
            "应转人工召回率分母": len(expected_handoff_denom),
            "转人工精确率分母": len(precision_denom),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="DPO 前专项评估评分（读采集原始 JSON）")
    parser.add_argument(
        "--raw",
        default=str(_DEFAULT_RAW),
        help="采集脚本产出的原始 JSON 路径（默认读取单样本冒烟结果）",
    )
    parser.add_argument(
        "--out",
        default=str(_DEFAULT_OUT),
        help="评分结果输出 JSON 路径",
    )
    args = parser.parse_args()

    raw_path = Path(args.raw).resolve()
    out_path = Path(args.out).resolve()

    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    samples: list[dict[str, Any]] = raw.get("samples", [])
    meta: dict[str, Any] = raw.get("_meta", {})

    judgments = [_judge(s) for s in samples]
    # 保留原有全量口径，确保既有 aggregate 的名称、算法与输出不变。
    aggregate = _aggregate([j for j in judgments if j["expected_types"]])
    # 新增有效回复口径：排除 reply_type 为空以及采集过程报错的记录。
    valid_reply_judgments = [
        j for j in judgments
        if j["expected_types"]
        and j["actual_reply_type"]
        and not j["error"]
    ]
    valid_reply_aggregate = _aggregate(valid_reply_judgments)
    valid_reply_aggregate["有效回复样本数"] = len(valid_reply_judgments)
    valid_reply_aggregate["排除的空回复或错误样本数"] = sum(
        1 for j in judgments
        if j["expected_types"]
        and (not j["actual_reply_type"] or j["error"])
    )

    payload = {
        "_meta": meta,
        "aggregate": aggregate,
        "aggregate_valid_reply": valid_reply_aggregate,
        "judgments": judgments,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("=== 五项指标 ===")
    print(json.dumps(aggregate, ensure_ascii=False, indent=2))
    print(f"\n评分结果写入 {out_path}")


if __name__ == "__main__":
    main()
