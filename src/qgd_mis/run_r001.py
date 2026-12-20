"""Run only R001 and write machine-readable and human-readable results."""

from __future__ import annotations

import json
from pathlib import Path

from .fixtures import HISTORICAL_DENSE_10, HISTORICAL_SPARSE_10
from .mis import adjacency_from_edges, validate_instance


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "raw" / "R001"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    hand_graphs = {
        "path_4": adjacency_from_edges(4, [(0, 1), (1, 2), (2, 3)]),
        "triangle_plus_edge_5": adjacency_from_edges(5, [(0, 1), (0, 2), (1, 2), (3, 4)]),
        "path_6": adjacency_from_edges(6, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]),
    }
    checks = {name: validate_instance(a) for name, a in hand_graphs.items()}
    historical = {
        "sparse_10": {
            "source": "paper fixed graph fixture",
            "expected_ground_state_count": 12,
            "expected_ground_energy": -5.0,
            "legacy_reported_ground_energy": -4.5,
            "actual": validate_instance(HISTORICAL_SPARSE_10),
        },
        "dense_10": {
            "source": "paper fixed graph fixture",
            "expected_ground_state_count": 5,
            "expected_ground_energy": -3.0,
            "legacy_reported_ground_energy": -12.0,
            "actual": validate_instance(HISTORICAL_DENSE_10),
        },
    }
    regression_failures = []
    for name, item in historical.items():
        actual = item["actual"]
        if actual["ground_state_count"] != item["expected_ground_state_count"]:
            regression_failures.append(
                f"{name}: expected {item['expected_ground_state_count']} ground states, "
                f"got {actual['ground_state_count']}"
            )
        if actual["ground_energy"] != item["expected_ground_energy"]:
            regression_failures.append(
                f"{name}: expected ground energy {item['expected_ground_energy']}, "
                f"got {actual['ground_energy']}"
            )

    payload = {
        "run_id": "R001",
        "scope": "M0 encoding and exact MIS sanity check only",
        "backend": "local CPU",
        "dependencies": ["python", "numpy"],
        "executed_runs": ["R001"],
        "not_executed": ["R002", "R003", "R004", "R005", "R006", "R007", "R008", "R009", "R010", "R011"],
        "hand_graphs": checks,
        "historical_regressions": historical,
        "regression_failures": regression_failures,
        "status": "FAILED" if regression_failures else "PASSED",
        "performance_claims_made": False,
    }
    (OUT / "R001_report.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# R001：MIS 编码与精确求解 sanity check",
        "",
        "- 执行范围：仅 R001；未执行 R002 及之后的 run。",
        "- 环境：Windows local CPU；Python + NumPy；未安装 MindQuantum、torch、networkx。",
        "- 性能结论：没有做，也没有从本次结果推出性能结论。",
        "",
        "## 手工图结果",
        "",
    ]
    for name, result in checks.items():
        lines += [
            f"### {name}",
            f"- n={result['n']}, edges={result['edge_count']}, states={result['state_count']}",
            f"- ground energy={result['ground_energy']}, degeneracy={result['ground_state_count']}",
            f"- ground states={', '.join(result['ground_bitstrings'])}",
            f"- all core checks pass={result['all_checks_pass']}",
            "",
        ]
    lines += ["## 旧稿固定图回归", ""]
    for name, item in historical.items():
        actual = item["actual"]
        lines += [
            f"### {name}",
            f"- source: `{item['source']}`",
            f"- expected: count={item['expected_ground_state_count']}, energy={item['expected_ground_energy']}",
            f"- actual: count={actual['ground_state_count']}, energy={actual['ground_energy']}",
            f"- actual ground states={', '.join(actual['ground_bitstrings'])}",
            "",
        ]
    if regression_failures:
        lines += ["## 失败原因", "", *[f"- {failure}" for failure in regression_failures], ""]
        lines += [
            "这些失败说明旧稿的固定图/能量标注与本次明确的 C(x) 编码不一致。",
            "没有修改旧图、旧 Notebook 或旧论文，也没有把旧稿数值改成通过。",
            "建议下一步从原始邻接矩阵或旧稿哈密顿量定义中确认固定图来源，并明确旧能量是否带有缩放或常数偏移。",
        ]
    else:
        lines += ["## 结论", "", "R001 全部通过。"]
    (OUT / "R001_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("R001 status:", payload["status"])
    print("Results:", OUT)
    for failure in regression_failures:
        print("FAIL:", failure)
    return 1 if regression_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
