#!/usr/bin/env python3
"""组件 A 第 4 条（侧内同义合并 + 跨侧去重）离线单元测试。无网络。

验证：
1. dedup_same_side：同一侧同一概念多个写法合并成一个（多写法进 forms）；
2. dedup_cross_side：同一概念跨侧时默认从疾病端移除（保靶点端）；
3. dedup_cross_side：疾病端太稀疏（<2）时反向保留在疾病端；
4. PCSK9 场景：LDL-C 只当一侧终点、另一侧可走到，不被误删为"靶点生理功能"。

运行：python chain/test_componentA3.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'chain'))
import axis_live as A  # noqa: E402


def _end(name, forms=None):
    return {"name": name, "forms": forms or [name]}


def _audit():
    return []


def test_same_side_merges_pathway_variant():
    """heme biosynthesis + heme biosynthesis pathway → 合并成一个。"""
    rows = [_end("heme biosynthesis pathway"), _end("heme biosynthesis")]
    kept = A.dedup_same_side(rows, audit=_audit(), side="target")
    assert len(kept) == 1, kept
    names = {n.casefold() for n in (kept[0]["forms"] or [])}
    assert "heme biosynthesis".casefold() in names, kept[0]["forms"]
    assert "heme biosynthesis pathway".casefold() in names, kept[0]["forms"]


def test_same_side_keeps_distinct():
    """不同概念的节点不合并。"""
    rows = [_end("heme biosynthesis"), _end("PBG")]
    kept = A.dedup_same_side(rows, audit=_audit(), side="target")
    assert len(kept) == 2, kept


def test_cross_side_drops_from_disease():
    """heme biosynthesis pathway 同时出现 → 从疾病端移除，靶点端保留。"""
    target = [_end("heme biosynthesis pathway"), _end("acute attacks")]
    disease = [_end("heme biosynthesis pathway"), _end("PBG"), _end("heme precursors")]
    t, d = A.dedup_cross_side(target, disease, audit=_audit())
    d_names = {x["name"].casefold() for x in d}
    t_names = {x["name"].casefold() for x in t}
    assert "heme biosynthesis pathway".casefold() in t_names, t
    assert "heme biosynthesis pathway".casefold() not in d_names, d
    assert "pbg" in d_names and "heme precursors" in d_names, d


def test_cross_side_reverse_when_disease_sparse():
    """疾病端只剩重复项时 → 反向保留在疾病端、从靶点端移除。"""
    target = [_end("LDL-C"), _end("LDLR")]
    disease = [_end("LDL-C"), _end("atheroma")]
    t, d = A.dedup_cross_side(target, disease, audit=_audit())
    d_names = {x["name"].casefold() for x in d}
    t_names = {x["name"].casefold() for x in t}
    assert "ldl-c" in d_names, d  # 反向保留：疾病端有 LDL-C
    assert "ldl-c" not in t_names, t  # 靶点端移除
    assert "ldlr" in t_names, t


def test_cross_side_no_shared_untouched():
    """无交集则原样返回。"""
    target = [_end("PCSK9"), _end("LDLR")]
    disease = [_end("foam cell"), _end("atheroma")]
    t, d = A.dedup_cross_side(target, disease, audit=_audit())
    assert len(t) == 2 and len(d) == 2, (t, d)


def test_pcsk9_ldl_is_junction_not_physiology():
    """PCSK9→LDL-C→动脉粥样硬化：LDL-C 是交界点，不应被当成"靶点生理功能"丢弃。"""
    # 去重只处理两端都当终点的情况；LDL-C 只在靶点端时不影响，疾病端发病链仍保留泡沫细胞。
    target = [_end("LDL-C")]
    disease = [_end("foam cell"), _end("atheroma")]
    t, d = A.dedup_cross_side(target, disease, audit=_audit())
    assert "ldl-c" in {x["name"].casefold() for x in t}, t
    assert len(d) == 2, d  # 无重复，疾病端不被删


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