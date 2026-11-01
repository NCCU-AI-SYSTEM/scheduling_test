from types import SimpleNamespace

from src.v5.listwise import parse_ranking, topic_card


def test_parse_ranking_one_based_dedup_and_range():
    assert parse_ranking('{"ranking": [3, 1, 3, 9, "2"]}', n=5, k=10) == [2, 0, 1]


def test_parse_ranking_cuts_to_k_and_rejects_garbage():
    assert parse_ranking('{"ranking": [1, 2, 3, 4]}', n=4, k=2) == [0, 1]
    assert parse_ranking("沒有 JSON", n=4, k=2) is None
    assert parse_ranking('{"ranking": [0, 99]}', n=4, k=2) is None


def test_topic_card_is_one_line():
    c = SimpleNamespace(name="資料庫系統", unit="資科三", objective="介紹關聯式資料庫\n與 SQL 查詢", syllabus="")
    card = topic_card(c, ["ER 模型", "正規化", "SQL"], n_topics=2, obj_chars=6)
    assert card == "資料庫系統｜資科三｜ER 模型、正規化｜介紹關聯式資" and "\n" not in card
