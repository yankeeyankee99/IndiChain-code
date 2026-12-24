#!/usr/bin/env python3
"""组件 A 第二层（LLM 身份分类 drop）离线单元测试。无网络。

验证 apply_identity 对 role="drop" 的处理：
1. 模型把某个端点标 role="drop" → 该端点从 kept 移除；
2. 被 drop 的端点记入 removed_writings（供 walk 阶段屏蔽同一写法）；
3. 其余 role（target/endpoint/node）行为不变（回归）。

运行：python chain/test_componentA2.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'chain'))
import axis_live as A  # noqa: E402


def _ends(*names):
    return [{"name": n} for n in names]


def test_drop_role_removes_endpoint():
    """role=drop 的端点应从 kept 移除，其余节点保留（node 是路径节点会留）。"""
    ends = _ends("Urine excretion", "amyloid fibril deposition")
    groups = [
        {"names": ["Urine excretion"], "display": "Urine excretion", "role": "drop"},
        {"names": ["amyloid fibril deposition"], "display": "amyloid fibril deposition", "role": "node"},
    ]
    kept, report = A.apply_identity(ends, groups)
    kept_names = {x["name"] for x in kept}
    assert "Urine excretion" not in kept_names, kept
    assert "amyloid fibril deposition" in kept_names, kept


def test_drop_role_in_removed_writings():
    """被 drop 的端点应进入 removed_writings，供 walk 屏蔽。"""
    ends = _ends("Urine excretion")
    groups = [{"names": ["Urine excretion"], "display": "Urine excretion", "role": "drop"}]
    kept, report = A.apply_identity(ends, groups)
    removed = A.removed_writings(report)
    assert "Urine excretion" in removed, removed


def test_endpoint_role_still_removed_from_target_walk():
    """回归：role=endpoint 的行为不变（作为终点被 remove，记入 applied）。"""
    ends = _ends("X")
    groups = [{"names": ["X"], "display": "X", "role": "endpoint"}]
    kept, report = A.apply_identity(ends, groups)
    roles = {i.get("role") for i in report.get("applied") or []}
    assert "endpoint" in roles, report


def test_unknown_role_still_skipped():
    """回归：未知 role 仍走 skipped，不崩溃。"""
    ends = _ends("X")
    groups = [{"names": ["X"], "display": "X", "role": "bogus"}]
    kept, report = A.apply_identity(ends, groups)
    assert any(i.get("reason") == "role" for i in report.get("skipped") or []), report


def test_drop_line_has_no_benchmark_names():
    """回归：drop 说明不得点名任何 benchmark 配对（防止把测试集答案写进方法提示词）。"""
    line = A._COMPA_DROP_LINE + A._DISEASE_SIDE_DROP_LINE
    banned = ["TTR", "transthyretin", "甲状腺素", "retinol", "胆汁性胆管炎",
              "PBC", "ALAS1", "C5", "IL13", "IL17A", "BTK", "SGLT2", "NR1H4",
              "高胆固醇", "动脉粥样硬化", "冠心病", "LDL", "PCSK9", "卟啉", "胆固醇"]
    hits = [b for b in banned if b.casefold() in line.casefold()]
    assert not hits, f"drop line leaks benchmark names: {hits}"
    # 四个类别仍要在，否则模型不知道 drop 什么
    for kw in ["定义性病理终点", "正常生理", "泛化", "无关并发症"]:
        assert kw in line, f"drop line lost category: {kw}"
    # 新语义：本病的核心临床后果/下游病理应保留
    assert "核心临床后果" in line or "临床后果" in line, line


# ---- fail-closed 与空身份（第 1/2 条改动） ----

def test_unassigned_name_not_kept():
    """回归：模型没写的名字不再默认保留（fail-closed），记入 unjudged。"""
    ends = _ends("kept node", "unjudged noise")
    groups = [{"names": ["kept node"], "display": "kept node", "role": "node"}]
    kept, report = A.apply_identity(ends, groups)
    kept_names = {x["name"] for x in kept}
    assert "kept node" in kept_names, kept
    assert "unjudged noise" not in kept_names, kept
    assert "unjudged noise" in report.get("unjudged"), report


def test_groups_none_keeps_nothing():
    """回归：groups 无法解析（groups=None）时不再全保留，只留 locked。"""
    ends = _ends("A", "B")
    kept, report = A.apply_identity(ends, None)
    assert kept == [], kept
    assert set(report.get("unjudged")) == {"A", "B"}, report
    assert report.get("missing") is True, report


def test_locked_survives_fail_closed():
    """回归：fail-closed 时已锁定节点仍保留。"""
    ends = _ends("new noise")
    locked = [{"name": "locked node"}]
    groups = None
    kept, report = A.apply_identity(ends, groups, locked=locked)
    kept_names = {x["name"] for x in kept}
    assert kept_names == {"locked node"}, kept
    assert "new noise" in report.get("unjudged"), report


def test_empty_groups_all_unjudged_nothing_kept():
    """回归：合法空 groups 明确否定 → 全部 unjudged，不保留。"""
    ends = _ends("FANCA", "FANCD2")
    kept, report = A.apply_identity(ends, [])
    assert kept == [], kept
    assert set(report.get("unjudged")) == {"FANCA", "FANCD2"}, report
    assert report.get("missing") is False, report


def test_identity_task_demands_exhaustive():
    """回归：IDENTITY_TASK 必须要求穷尽覆盖，且禁止空 groups。"""
    task = A.IDENTITY_TASK
    assert "不要漏掉任何一个序号" in task, task
    assert "不要回答一个空的 groups" in task, task


def test_drop_group_survives_id_conflict():
    """回归（关键）：drop 组即使成员 id 各异，也必须被删，不能被 conflict 分支反转保留。

    这源自 PCSK9 复测发现的 bug：模型把几百个异构词（Aortic stenosis、
    Hypercholesterolemia、Angina、Metabolic disorder…）一次性判成 role=drop，
    成员 MeSH/UniProt id 互相冲突，旧代码先把它们送进 conflict（保留独立节点），
    把模型的"删掉"反转为"保留"。
    """
    ends = [
        {"name": "Aortic stenosis", "record": {"mesh": "D001024"}},
        {"name": "Metabolic disorder", "record": {"mesh": ""}},
        {"name": "Inflammation", "record": {"mesh": "D007249"}},
    ]
    groups = [
        {"names": ["Aortic stenosis", "Metabolic disorder", "Inflammation"],
         "display": "Aortic stenosis", "role": "drop"},
    ]
    kept, report = A.apply_identity(ends, groups)
    assert kept == [], kept
    # 全部进 applied（role=drop），不是 conflicts
    assert (report.get("conflicts") or []) == [], report
    applied = report.get("applied") or []
    assert len(applied) == 1 and applied[0]["role"] == "drop", report
    removed = A.removed_writings(report)
    assert "Aortic stenosis" in removed and "Inflammation" in removed, removed


# ---- 第 3 条：疾病侧 drop 措辞 ----

def test_side_drop_line_disease_only():
    """回归：side_drop_line 只在疾病侧非空，且不含 benchmark 名。"""
    import os
    os.environ["INDICHAIN_COMPA"] = "on"
    import importlib
    importlib.reload(A)
    try:
        assert "正常生理过程" in A._side_drop_line("disease"), A._side_drop_line("disease")
        assert A._side_drop_line("target") == "", A._side_drop_line("target")
        keys = A.IDENTITY_TASK.format(
            target="T", disease="D", mesh="", card="", locked_text="", listed="(none)",
            compa_drop_line=A._COMPA_DROP_LINE, side_line=A._side_drop_line("disease"),
        )
        assert "正常生理过程" in keys, keys
        # 疾病侧判据不得点名 benchmark 靶点
        for b in ["TTR", "ALAS1", "PCSK9", "LDL", "heme"]:
            assert b.casefold() not in A._DISEASE_SIDE_DROP_LINE.casefold(), b
    finally:
        del os.environ["INDICHAIN_COMPA"]
        importlib.reload(A)


def test_side_drop_line_off_when_compa_off():
    """回归：COMPA off 时疾病侧也不注入判据。"""
    import os
    os.environ.pop("INDICHAIN_COMPA", None)
    import importlib
    importlib.reload(A)
    try:
        assert A._side_drop_line("disease") == ""
    finally:
        importlib.reload(A)


def run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"OK  {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if run_all() else 0)