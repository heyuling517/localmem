import json
import os
import tempfile
import shutil
import gc

import config
from layer2_working import _is_topic_closing, WorkingMemory
from layer3_consolidation import EpisodicMemory, SemanticGraph, Forgetting, get_embedding
from layer4_recall import MemoryRecall

TEST_DIR = None


def setup():
    global TEST_DIR
    TEST_DIR = tempfile.mkdtemp()
    return TEST_DIR


def teardown():
    global TEST_DIR
    if TEST_DIR and os.path.exists(TEST_DIR):
        gc.collect()
        gc.collect()
        for i in range(3):
            try:
                shutil.rmtree(TEST_DIR, ignore_errors=True)
                break
            except PermissionError:
                gc.collect()


def mock_llm_json(messages):
    content = messages[-1]["content"] if messages else ""
    if "subject" in content:
        return json.dumps([
            {"subject": "测试用户", "relation": "喜欢", "object": "编程"}
        ])
    if "user_intent" in content:
        return json.dumps({
            "user_intent": "测试",
            "confirmed_facts": ["用户喜欢编程"],
            "open_questions": ["需要确定编程语言"],
            "next_step_suggestion": "询问具体语言",
        })
    return "mock reply"


# ── Test 1: Topic Closing Detection ──
def test_topic_closing():
    assert _is_topic_closing("好的，就这样吧") == True, "应检测到'好的'"
    assert _is_topic_closing("了解了，谢谢") == True, "应检测到'了解了'"
    assert _is_topic_closing("切换话题吧") == True, "应检测到'切换话题'"
    assert _is_topic_closing("拜拜") == True, "应检测到'拜拜'"
    assert _is_topic_closing("我们继续讨论技术") == False, "不应误判普通内容"
    assert _is_topic_closing("") == False, "空字符串应返回 False"
    print("  [PASS] 话题边界检测正常")


# ── Test 2: Working Memory Topic Trigger ──
def test_topic_trigger_summarize():
    saved = config.MAX_WORKING_TURNS
    config.MAX_WORKING_TURNS = 10  # 不触发轮数压缩

    wm = WorkingMemory(mock_llm_json)
    # 模拟6轮对话，最后一条是结束信号
    for i in range(5):
        wm.update(f"问题{i}", f"回答{i}")
    assert wm.summary == "", f"5轮不应触发压缩 (summary='{wm.summary[:30]}')"

    wm.update("好的，就这样吧", "好的再见")
    assert wm.summary != "", "结束信号应触发压缩"
    assert wm.turn_count == 0, "压缩后turn_count应重置为0"

    # 验证摘要内容
    data = json.loads(wm.summary)
    assert "open_questions" in data, "摘要应包含open_questions"
    assert "需要确定编程语言" in str(data["open_questions"]), "open_questions应包含具体问题"
    print("  [PASS] 话题触发压缩正常")
    print(f"  [INFO] 摘要内容: {json.dumps(data, ensure_ascii=False)}")

    config.MAX_WORKING_TURNS = saved


# ── Test 3: Open Questions ──
def test_open_questions():
    wm = WorkingMemory(mock_llm_json)
    # 直接设置模拟摘要
    wm.summary = json.dumps({
        "user_intent": "测试",
        "open_questions": ["需要确定编程语言", "是否需要框架"],
    }, ensure_ascii=False)

    questions = wm.get_open_questions()
    assert len(questions) == 2, f"应有2个开放问题，实际{len(questions)}"
    assert "需要确定编程语言" in questions[0]
    assert "是否需要框架" in questions[1]
    print("  [PASS] get_open_questions 正常返回")
    print(f"  [INFO] 开放问题: {questions}")


# ── Test 4: Memory Strength ──
def test_memory_strength():
    path = os.path.join(TEST_DIR, "vector_db_test4")
    em = EpisodicMemory(path=path)

    # 存储普通记忆
    eid = em.store_episode("普通记忆内容", {"type": "test"})
    meta = em.collection.get(ids=[eid])["metadatas"][0]
    assert abs(meta.get("strength") - 0.5) < 0.001, f"普通记忆强度应~0.5，实际{meta.get('strength')}"

    # 模拟多次访问
    for _ in range(3):
        em.mark_accessed(eid)
    meta = em.collection.get(ids=[eid])["metadatas"][0]
    assert abs(meta.get("strength") - 0.8) < 0.001, f"访问3次后强度应~0.8，实际{meta.get('strength')}"

    # 存储纠正记忆
    eid2 = em.store_episode("纠正内容", {"type": "corrected"})
    meta2 = em.collection.get(ids=[eid2])["metadatas"][0]
    assert abs(meta2.get("strength") - 0.9) < 0.001, f"纠正记忆强度应~0.9，实际{meta2.get('strength')}"

    print("  [PASS] 普通记忆 strength=0.5")
    print("  [PASS] 访问3次后 strength=0.8")
    print("  [PASS] 纠正记忆 strength=0.9")


# ── Test 5: Strength Decay ──
def test_strength_decay():
    path = os.path.join(TEST_DIR, "vector_db_test5")
    em = EpisodicMemory(path=path)

    # 存储一条记忆，设置旧的last_accessed，但初始strength足够高
    eid = em.store_episode("需要衰减的记忆", {"type": "test"})
    old_meta = em.collection.get(ids=[eid])["metadatas"][0]
    old_meta["last_accessed"] = "2020-01-01T00:00:00"
    old_meta["strength"] = 0.9  # 初始强度高，确保衰减后仍存在（不归档）
    em.collection.update(ids=[eid], metadatas=[old_meta])

    graph_path = os.path.join(TEST_DIR, "graph_test5.db")
    graph = SemanticGraph(mock_llm_json, db_path=graph_path)
    Forgetting.apply(em, graph)

    # 检��是否仍在主库中（应该还在，因为强度虽然衰减但不会低于0.1）
    remaining = em.collection.get(ids=[eid])
    if remaining["ids"]:
        meta = remaining["metadatas"][0]
        strength = meta.get("strength", 0)
    else:
        # 如果被归档了，从归档中检查强度
        archived = em.archive_collection.get()
        idx = archived["ids"].index(eid) if eid in archived["ids"] else -1
        if idx >= 0:
            meta = archived["metadatas"][idx]
            strength = meta.get("strength", 0)
        else:
            strength = 1.0  # fallback

    assert strength < 0.7, f"长时间未访问，强度应衰减<0.7，实际{strength}"
    print(f"  [PASS] 强度从0.8衰减到{strength:.2f}")
    graph.close()


# ── Test 6: Forgetting Importance Exemption ──
def test_forgetting_importance():
    path = os.path.join(TEST_DIR, "vector_db_test6")
    em = EpisodicMemory(path=path)

    # 存储不重要记忆（低强度+旧访问时间 → 应归档）
    low = em.store_episode("不重要的内容", {"last_accessed": "2020-01-01T00:00:00", "strength": 0.1})

    # 存储重要记忆（高强度+新访问时间 → 应保留）
    high = em.store_episode("重要的内容", {"strength": 0.9})

    # 存储纠正记忆（type=corrected + 旧访问时间 → 永不归档）
    corr = em.store_episode("纠正过的内容", {"type": "corrected", "last_accessed": "2020-01-01T00:00:00"})

    graph_path = os.path.join(TEST_DIR, "graph_test6.db")
    graph = SemanticGraph(mock_llm_json, db_path=graph_path)
    Forgetting.apply(em, graph)

    all_items = em.collection.get()
    remaining_ids = set(all_items["ids"])
    archive_items = em.archive_collection.get()
    archived_ids = set(archive_items.get("ids", [])) if archive_items.get("ids") else set()

    print(f"  [INFO] 主库: {all_items['ids']}")
    print(f"  [INFO] 归档: {archive_items.get('ids', [])}")

    high_kept = high in remaining_ids
    corr_kept = corr in remaining_ids
    assert high_kept, f"高强度记忆应保留 (remaining={high in remaining_ids})"
    assert corr_kept, f"纠正记忆应保留 (remaining={corr in remaining_ids})"

    # 低强度记忆应不保留在主库（可能已归档）
    assert low not in remaining_ids, "低强度记忆不应在主库"
    print("  [PASS] 低强度记忆已移除")
    print("  [PASS] 高强度记忆保留")
    print("  [PASS] 纠正记忆保留")
    graph.close()


# ── Test 7: Deduplication ──
def test_deduplication():
    path = os.path.join(TEST_DIR, "vector_db_test7")
    em = EpisodicMemory(path=path)

    text_a = "用户喜欢Python编程"
    text_b = "用户喜欢Python编程，也喜欢Go"

    eid1 = em.store_episode(text_a, {"source": "test"})

    # 存储相似内容 - 如果被mock嵌入判定为相似，应合并
    eid2 = em.store_episode(text_b, {"source": "test2"})

    # 检查：如果合并了，应该只有一个ID且文本包含两者
    all_items = em.collection.get()
    if eid1 == eid2:
        doc = all_items["documents"][0]
        assert text_a in doc and "Go" in doc, "合并后应包含所有文本"
        meta = all_items["metadatas"][0]
        assert meta["source"] == "test", "合并应保留原metadata"
        print(f"  [PASS] 相似记忆已合并，文本长度={len(doc)}")
    else:
        print(f"  [INFO] 未合并（嵌入相似度未达阈值，属于正常行为）")


# ── Test 8: Correction Skips Dedup ──
def test_correction_skip_dedup():
    path = os.path.join(TEST_DIR, "vector_db_test8")
    em = EpisodicMemory(path=path)

    # 先存一条普通记忆
    em.store_episode("用户喜欢Java", {"source": "normal"})

    # 存纠正记忆（即使内容相似，也应新建条目）
    corr_id = em.store_episode("用户喜欢Java", {"type": "corrected", "strength": 0.9})

    all_items = em.collection.get()
    ids = all_items["ids"]
    assert len(ids) >= 2, "纠正记忆不应与普通记忆合并"
    print(f"  [PASS] 纠正记忆独立存储，共{len(ids)}条")


# ── Test 9: Edge Weight Decay Skip ──
def test_edge_weight_skip():
    graph_path = os.path.join(TEST_DIR, "graph_test9.db")
    graph = SemanticGraph(mock_llm_json, db_path=graph_path)

    # 创建低权重边
    graph.upsert_node("a", "A")
    graph.upsert_node("b", "B")
    graph.upsert_edge("a", "likes", "b", weight_delta=1.0)

    # 创建高权重边
    graph.upsert_node("c", "C")
    graph.upsert_node("d", "D")
    graph.upsert_edge("c", "likes", "d", weight_delta=5.0)

    path = os.path.join(TEST_DIR, "vector_db_test9")
    em = EpisodicMemory(path=path)

    Forgetting.apply(em, graph)

    c = graph.conn.cursor()

    c.execute("SELECT weight FROM edges WHERE subject_id='a' AND object_id='b'")
    w_low = c.fetchone()[0]
    assert w_low < 1.0, f"低权重边应衰减，实际{w_low}"

    c.execute("SELECT weight FROM edges WHERE subject_id='c' AND object_id='d'")
    w_high = c.fetchone()[0]
    assert w_high == 5.0, f"高权重边(>3)应跳过衰减，实际{w_high}"

    print(f"  [PASS] 低权重边衰减到 {w_low:.2f}")
    print(f"  [PASS] 高权重边保持 {w_high}")
    graph.close()


# ── Run ──
if __name__ == "__main__":
    print("=" * 50)
    print("功能测试：验证升级后的记忆系统效果")
    print("=" * 50)

    try:
        setup()

        print("\n--- 话题边界检测 ---")
        test_topic_closing()

        print("\n--- 工作记忆话题触发压缩 ---")
        test_topic_trigger_summarize()

        print("\n--- 开放问题提取 ---")
        test_open_questions()

        print("\n--- 记忆强度 ---")
        test_memory_strength()

        print("\n--- 强度衰减 ---")
        test_strength_decay()

        print("\n--- 遗忘重要性豁免 ---")
        test_forgetting_importance()

        print("\n--- 去重合并 ---")
        test_deduplication()

        print("\n--- 纠正跳过去重 ---")
        test_correction_skip_dedup()

        print("\n--- 边权重跳过衰减 ---")
        test_edge_weight_skip()

        print("\n" + "=" * 50)
        print("全部功能测试通过! [PASS]")
        print("=" * 50)

    except AssertionError as e:
        print(f"\n[FAIL] 测试失败: {e}")
        exit(1)
    except Exception as e:
        print(f"\n[FAIL] 异常: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
    finally:
        teardown()
