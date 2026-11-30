# v5 階段 1：評估精度與規劃器 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 每個 R 子集比較都附 paired bootstrap CI，並用規則抽取、取樣投票、指名雙路三個改動縮小規劃器與人工規劃的落差。

**Architecture:** 不改 v4 檢索流程的主幹。規劃器的改動做成新的規劃檔（`data/v4/plans/<slug>.<variant>.jsonl`），沿用 `run_e2e run --planner <slug>.<variant>` 讀取；只有軟條件加分與指名雙路需要動 `src/v4/pipeline.py`。新程式放 `src/v5/`、`scripts/v5/`。

**Tech Stack:** Python 3.13、numpy、pytest、Ollama（hopelab）。

**Spec:** `docs/v5/ROADMAP.md`（A1、B1、B3、B5）

## Global Constraints

- 封閉詞彙維度：`weekday`、`hour_range`、`course_lang`、`point`、`kind`（只含 通識、選修、體育）、`lmt_kind`。開放維度：`unit`，以及 `kind` 的 必修、群修。
- 時段文字的範圍沿用 `src/v4/planner.py` 的 PLAN_PROMPT：早上 [8,12]、中午 [12,13]、下午 [13,18]、晚上 [18,24]、早八 [8,9]。節次代碼沿用 `src/loader/time_parser.py` 的 `PERIOD_CHARS` 與 `_start_hour`／`_end_hour`（1=8 點起、D=13、E=18）。
- 否定只套用在 `weekday`、`hour_range`、`course_lang`；`kind`、`lmt_kind`、`point` 不產生 must_not。
- bootstrap 與 randomization 預設 10,000 次，種子 20261102。
- 比較的主指標是 `ndcg_class`（以課程計 nDCG@10），子集指標見 Task 2 的預設比較表。
- 本機主 repo 的 `.venv` 已損壞，所有 pytest 都在 hopelab 的 v5 目錄跑（先 rsync）。`data/1142.db` 是 git 追蹤的相對 symlink，在 worktree 裡是斷的，不要改它；本機測試不得讀 1142.db 或 course_struct.db，需要資料的步驟都在 hopelab 執行。
- 不改 `r_gold.jsonl` 與 `r_qrels.jsonl`。評審仍是 qwen3:14b。
- 已定使用者決策見 ROADMAP §2；文件寫作照 `~/.config/claude/rules/common/writing-style.md`，日期寫 2026/11/02。

## Review Focus

1. 規劃檔缺 qid（規劃失敗或中斷）：`load_plans` 遇到缺的 qid 時，`stage_run` 應退回 `Plan(need=query)`，不應 KeyError。測試加在 Task 4。
2. 兩個系統的逐題資料 qid 集合不同：significance 只比交集，並在輸出寫出交集題數。測試加在 Task 2。
3. 規則抽出 想學英文、英文課 這類主題用語：不能產生 course_lang。測試加在 Task 4。
4. 投票時某次取樣 JSON 解析失敗：該次視為空條件參與投票，不讓整題失敗。測試加在 Task 5。
5. 指名雙路時指名的課不存在於目錄：退回一般條件檢索結果，不回空清單。測試加在 Task 6。

---

### Task 1: 逐題指標輸出與輸出目錄參數

**Files:**
- Modify: `scripts/v4/run_e2e.py`（`OUT` 改由參數決定；`stage_score` 拆出逐題計算）
- Test: `tests/test_v5_e2e_score.py`

**Interfaces:**
- Produces: `query_metrics(r: dict, ranked: list[str], ctx: ScoreContext) -> tuple[list[str], dict] | None`，回傳 (所屬群組, 指標 dict)；out_of_scope／unsupported 題回 None。群組名稱與現行一致：ALL、lookup、topic、cond_only、has_cond、has_pref、pref_only。
- Produces: `ScoreContext` dataclass，欄位 `meta, cmap, aspects, qrels, ideal, ideal_class, key_of, members`。
- Produces: `stage_score` 另外寫 `<out>/per_query.jsonl`，每列 `{"system": str, "qid": str, "groups": list[str], **metrics}`。
- Produces: CLI `--out-dir`，預設 `results/v4/e2e`；`run`、`judge`、`score` 都用它。

- [ ] **Step 1: 寫失敗的測試**

```python
def test_query_metrics_lookup_hit_at_rank_two():
    ctx = make_ctx(meta={"a": M, "b": M}, names={"a": ("統計學", "王"), "b": ("藏語", "黃")})
    r = {"qid": "q1", "ref": {"need": "", "named_course": "藏語", "named_teacher": "黃",
                              "must": {}, "must_not": {}, "prefs": [], "intents": ["lookup"]}}
    groups, m = query_metrics(r, ["a", "b"], ctx)
    assert groups == ["ALL", "lookup"] and m["mrr"] == 0.5 and m["hit1"] == 0.0

def test_query_metrics_skips_out_of_scope():
    r = {"qid": "q2", "ref": {"need": "x", "named_course": None, "named_teacher": None,
                              "must": {}, "must_not": {}, "prefs": [], "intents": ["out_of_scope"]}}
    assert query_metrics(r, ["a"], make_ctx(meta={"a": M})) is None
```

`make_ctx` 與 `M`（最小 meta dict）寫在測試檔內，課程物件用 `types.SimpleNamespace(course=SimpleNamespace(name=..., teacher=...))`。

- [ ] **Step 2: 執行確認失敗**

Run: `.venv/bin/python -m pytest -q tests/test_v5_e2e_score.py`
Expected: FAIL，`ImportError: cannot import name 'query_metrics'`

- [ ] **Step 3: 重構 `stage_score`**

把現有迴圈內每題的計算原樣搬進 `query_metrics`，`stage_score` 改成建 `ScoreContext` 後呼叫它、彙總、並寫 `per_query.jsonl`。`OUT` 改成模組變數由 `main()` 依 `--out-dir` 設定。

- [ ] **Step 4: 測試通過**

Run: `.venv/bin/python -m pytest -q tests/test_v5_e2e_score.py`
Expected: PASS

- [ ] **Step 5: 在 hopelab 驗證彙總不變**（Task 7 的環境建好後執行）

Run: `cp results/v4/e2e/scores.json /tmp/scores.before.json && .venv/bin/python -m scripts.v4.run_e2e score --aspects data/v4/aspects/gemma4_12b.jsonl && diff <(python -m json.tool /tmp/scores.before.json) <(python -m json.tool results/v4/e2e/scores.json)`
Expected: 沒有輸出；`results/v4/e2e/per_query.jsonl` 有 24 個系統 × 約 176 列。

- [ ] **Step 6: Commit**

```bash
git add scripts/v4/run_e2e.py tests/test_v5_e2e_score.py
git commit -m "refactor(e2e): per-query metrics and configurable output dir"
```

### Task 2: 配對檢定與顯著性報表

**Files:**
- Create: `src/v5/__init__.py`、`src/v5/stats.py`、`scripts/v5/__init__.py`、`scripts/v5/significance.py`
- Test: `tests/test_v5_stats.py`

**Interfaces:**
- Consumes: Task 1 的 `per_query.jsonl`。
- Produces: `BootResult(diff: float, lo: float, hi: float, n: int)`（frozen dataclass），`diff` 是 `mean(b) - mean(a)`。
- Produces: `paired_bootstrap(a: Sequence[float], b: Sequence[float], n_boot: int = 10000, seed: int = 20261102, alpha: float = 0.05) -> BootResult`
- Produces: `randomization_test(a: Sequence[float], b: Sequence[float], n_perm: int = 10000, seed: int = 20261102) -> float`，雙尾 sign-flip p 值，下限 `1 / (n_perm + 1)`。
- Produces: `pair_rows(rows: list[dict], base: str, cand: str, metric: str, group: str) -> tuple[list[str], list[float], list[float]]`，只取兩系統都有該 metric 且 groups 含 group 的 qid 交集，依 qid 排序。
- Produces: CLI `python -m scripts.v5.significance --per-query <path> [--pairs <json>] [--show N] --out results/v5/significance.md`。`--pairs` 是 `[{"base", "cand", "metric", "group"}]`；省略時用下方預設比較表。`--show N` 對每個比較列出 cand 比 base 差最多的 N 題（qid、query、兩邊分數）。

預設比較表（重算 v4 報告中的結論）：

| base | cand | metric | group |
|---|---|---|---|
| prod | v4s_g12b_merge_namedfix | ndcg_class | ALL |
| v4_e4b | v4_e4b_norerank | ndcg | ALL |
| v4_e4b | v4_e4b_bgem3 | ndcg | ALL |
| v4_e4b | v4_e4b_hype | ndcg | ALL |
| v4_e4b | v4_e4b_nocond | mrr | lookup |
| v4_e4b | v4_g12b | ndcg | has_cond |
| v4_g12b | v4_goldplan | ndcg | has_cond |
| v4s_g12b_merge_namedfix | v4s_g12b_merge_namedfix_norerank | ndcg_class | ALL |
| v4_g12b_merge_namedfix | v4s_g12b_merge_namedfix | pref_align | has_pref |

- [ ] **Step 1: 寫失敗的測試**

```python
def test_identical_runs():
    a = [0.2, 0.5, 0.9, 0.4]
    r = paired_bootstrap(a, a)
    assert (r.diff, r.lo, r.hi, r.n) == (0.0, 0.0, 0.0, 4)
    assert randomization_test(a, a) == 1.0

def test_constant_shift():
    a = [i / 100 for i in range(50)]
    b = [x + 0.1 for x in a]
    r = paired_bootstrap(a, b)
    assert r.diff == pytest.approx(0.1) and r.lo == pytest.approx(0.1) and r.hi == pytest.approx(0.1)
    assert randomization_test(a, b) < 0.001

def test_length_mismatch_and_empty():
    with pytest.raises(ValueError):
        paired_bootstrap([0.1], [0.1, 0.2])
    with pytest.raises(ValueError):
        paired_bootstrap([], [])

def test_pair_rows_intersection():
    rows = [{"system": "a", "qid": "q1", "groups": ["ALL"], "ndcg": 0.5},
            {"system": "a", "qid": "q2", "groups": ["ALL"], "ndcg": 0.1},
            {"system": "b", "qid": "q2", "groups": ["ALL"], "ndcg": 0.3},
            {"system": "b", "qid": "q3", "groups": ["ALL"], "ndcg": 0.9}]
    assert pair_rows(rows, "a", "b", "ndcg", "ALL") == (["q2"], [0.1], [0.3])
```

- [ ] **Step 2: 執行確認失敗**

Run: `.venv/bin/python -m pytest -q tests/test_v5_stats.py`
Expected: FAIL，`ModuleNotFoundError: No module named 'src.v5'`

- [ ] **Step 3: 實作 `src/v5/stats.py`**

bootstrap 對逐題差 `d = b - a` 重抽樣，取平均的 `alpha/2`、`1-alpha/2` 分位數；用 `numpy.random.default_rng(seed)`。randomization 對 `d` 隨機翻號，p = (|翻號後平均| ≥ |觀察平均| 的次數 + 1) / (n_perm + 1)；全部差為 0 時直接回 1.0。

- [ ] **Step 4: 測試通過**

Run: `.venv/bin/python -m pytest -q tests/test_v5_stats.py`
Expected: PASS

- [ ] **Step 5: 實作 `scripts/v5/significance.py`**

輸出 markdown 表格，欄位：base、cand、group、metric、n、base 平均、cand 平均、差、95% CI、p。query 文字從 `data/v4/rset/r_gold.jsonl` 取。

- [ ] **Step 6: Commit**

```bash
git add src/v5 scripts/v5 tests/test_v5_stats.py
git commit -m "feat(v5): paired bootstrap and randomization test for R-set comparisons"
```

### Task 3: 規劃器錯誤歸因

**Files:**
- Create: `src/v5/plan_diff.py`、`scripts/v5/planner_errors.py`
- Test: `tests/test_v5_plan_diff.py`

**Interfaces:**
- Produces: `DimError(dim: str, kind: str, side: str)`（frozen dataclass）。`kind` 是 `missing`（gold 有、pred 沒有）、`extra`（pred 有、gold 沒有）、`wrong`（兩邊都有、值不同）、`flipped`（gold 在 must、pred 在 must_not，或反之）。`side` 是 `must` 或 `must_not`，flipped 記 gold 的那一側。
- Produces: `diff_conditions(gold: ConditionResult, pred: ConditionResult) -> list[DimError]`。值的比較：list 先排序；`point` 用 float；`hour_range` 比兩端。
- Produces: `CLOSED_DIMS: tuple[str, ...] = ("weekday", "hour_range", "course_lang", "point", "kind", "lmt_kind")`。
- Produces: CLI `python -m scripts.v5.planner_errors <model> ...`，印出每個模型每個維度各 kind 的次數，以及錯誤落在 CLOSED_DIMS 的比例；`kind` 維度的值只有 必修、群修 時算開放維度。另寫 `results/v5/planner_errors.json`。

- [ ] **Step 1: 寫失敗的測試**

```python
def C(must=None, not_=None):
    return ConditionResult(must=must or {}, must_not=not_ or {})

def test_missing_extra_wrong():
    gold = C({"weekday": [3], "hour_range": [13, 18]})
    pred = C({"weekday": [4], "course_lang": ["英文"]})
    assert set(diff_conditions(gold, pred)) == {
        DimError("weekday", "wrong", "must"), DimError("hour_range", "missing", "must"),
        DimError("course_lang", "extra", "must")}

def test_flipped_and_equal_lists():
    gold = C({"weekday": [2, 4]}, {"hour_range": [8, 9]})
    pred = C({"weekday": [4, 2], "hour_range": [8, 9]})
    assert diff_conditions(gold, pred) == [DimError("hour_range", "flipped", "must_not")]

def test_point_float_equal():
    assert diff_conditions(C({"point": 2}), C({"point": 2.0})) == []
```

- [ ] **Step 2: 執行確認失敗**

Run: `.venv/bin/python -m pytest -q tests/test_v5_plan_diff.py`
Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 實作 `diff_conditions` 與 CLI**

- [ ] **Step 4: 測試通過**

Run: `.venv/bin/python -m pytest -q tests/test_v5_plan_diff.py`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/v5/plan_diff.py scripts/v5/planner_errors.py tests/test_v5_plan_diff.py
git commit -m "feat(v5): per-dimension planner error attribution"
```

### Task 4: 封閉詞彙條件的規則抽取（B1）

**Files:**
- Create: `src/v5/slots.py`、`scripts/v5/make_plans.py`
- Modify: `scripts/v4/run_e2e.py`（缺 qid 時退回 `Plan(need=query)`）
- Test: `tests/test_v5_slots.py`

**Interfaces:**
- Consumes: `CLOSED_DIMS`（Task 3）、`PERIOD_CHARS`、`_start_hour`、`_end_hour`（`src/loader/time_parser.py`）。
- Produces: `extract(query: str) -> ConditionResult`，只填 CLOSED_DIMS。
- Produces: `merge_conditions(llm: ConditionResult, rules: ConditionResult, policy: str) -> ConditionResult`。`policy="rules"`：CLOSED_DIMS 只用規則的值，開放維度用 LLM 的；`policy="fill"`：規則有的維度用規則，規則沒有的用 LLM。
- Produces: CLI `python -m scripts.v5.make_plans rules --base <model> --policy rules|fill`，讀 `data/v4/plans/<slug>.jsonl`，寫 `data/v4/plans/<slug>.rules_<policy>.jsonl`，欄位與原規劃檔相同。

規則細節：

- 子句切分：依 `，,。；;、？?！!` 切；空白不切（早八 不要 體育 要留在同一句）。
- 否定提示詞（子句內出現即整句的時間、星期、語言算 must_not）：不要、不想、避開、除了、以外、不在、不是、沒課、放假、不要有課。
- 星期：週X、星期X、禮拜X；一到日的字後面（可隔一個空白）直接接節次代碼（一 D56、二 34），但前一字是 大、第 時不算（大四 不是週四），代碼後接 學分 也不算；週一到週三 展開成 [1,2,3]。
- 時段：先找節次代碼，出現位置有四種：上一條的星期字後、早上／中午／下午／晚上 之後（中午 56）、兩個以上的 A–H 字母（EFG）、數字後接 節（12 節）。找到就用代碼的範圍並忽略同句的時段詞；否則用時段詞。同一側多個範圍取聯集的最小起點與最大終點。
- 語言：`中文(班|授課|上課|的(?!通識))` 為 中文；`英文授課|英語授課|全英|EMI` 為 英文，在否定子句裡改成 must_not 英文，但同句有 中文 時只留 must 中文。想學英文、英文課、英文口說 不產生語言。
- 學分：`(?<!\d)([1-3一二三])\s*學分`，前面有 湊到、總共、還差 且數字大於 3 時忽略；只接受 1–3。
- lmt_kind：`人文|社會|自然|中文|外文|資訊|書院` 加 通識；找到後從文字移除再判斷 kind。
- kind：剩下的文字有 通識 為 通識；有 選修 為 選修；有 體育 為 體育。必修、群修 不由規則產生。

- [ ] **Step 1: 寫失敗的測試**

用 R 子集標準答案的 22 句當參數化案例，比較前先 `canon()`：lmt_kind 存在時拿掉 kind 的 通識。

```python
GOLD = [
    ("週三下午有什麼通識可以修", {"weekday": [3], "hour_range": [13, 18], "kind": ["通識"]}, {}),
    ("不要早八，有沒有下午的體育課", {"kind": ["體育"], "hour_range": [13, 18]}, {"hour_range": [8, 9]}),
    ("我週五想放假，有哪些選修不在週五", {"kind": ["選修"]}, {"weekday": [5]}),
    ("一 D56 這個時段有沒有外院可以修的課", {"weekday": [1], "hour_range": [13, 16]}, {}),
    ("晚上 EFG 有開什麼有趣的課", {"hour_range": [18, 21]}, {}),
    ("二 34 跟四 34 都空著，可以填什麼", {"weekday": [2, 4], "hour_range": [10, 12]}, {}),
    ("中午 56 有沒有不錯的通識", {"kind": ["通識"], "hour_range": [14, 16]}, {}),
    ("早上 12 節的課有比較不擠的嗎", {"hour_range": [8, 10]}, {}),
    ("我還差 4 學分社會通識，有推薦的嗎", {"lmt_kind": ["社會通識"]}, {}),
    ("大四最後一學期還差 3 學分自然通識，選什麼最保險", {"lmt_kind": ["自然通識"], "point": 3}, {}),
    ("中文通識還差 2 學分，有沒有寫作負擔小的", {"lmt_kind": ["中文通識"], "point": 2}, {}),
    ("非本院可以選 EMI 的政治學概論嗎", {"course_lang": ["英文"]}, {}),
    ("不想修英文授課的，有中文班的國際金融嗎", {"course_lang": ["中文"]}, {}),
    ("想練英文口說，有沒有討論很多的全英課", {"course_lang": ["英文"]}, {}),
    ("想找週二或週四下午、外院能修、跟行銷有關的 3 學分課", {"weekday": [2, 4], "hour_range": [13, 18], "point": 3}, {}),
    ("有沒有甜涼又不用分組、而且不是早八的社會通識", {"lmt_kind": ["社會通識"]}, {"hour_range": [8, 9]}),
    ("不要週一、不要分組、不要期末考，有什麼通識", {"kind": ["通識"]}, {"weekday": [1]}),
    ("週五沒課、loading 輕、自然通識 2 學分", {"lmt_kind": ["自然通識"], "point": 2}, {"weekday": [5]}),
    ("不想再修英文授課了，有沒有中文的經濟相關選修，週四以外", {"course_lang": ["中文"], "kind": ["選修"]}, {"weekday": [4]}),
    ("我還差人文通識 2 學分，想要甜、不點名、晚上的", {"lmt_kind": ["人文通識"], "point": 2, "hour_range": [18, 24]}, {}),
    ("早上不要有課、週五不要有課，還要湊到 18 學分", {}, {"hour_range": [8, 12], "weekday": [5]}),
    ("早八 不要 體育", {"kind": ["體育"]}, {"hour_range": [8, 9]}),
]

@pytest.mark.parametrize("query,must,must_not", GOLD)
def test_extract_matches_gold(query, must, must_not):
    got = extract(query)
    assert canon(got.must) == canon(must) and canon(got.must_not) == canon(must_not)

@pytest.mark.parametrize("query", ["想學英文", "有推薦的英文課嗎", "這學期必修很重，想找一門輕鬆的課",
                                   "大四有優先嗎", "還要湊到 13 學分"])
def test_no_false_conditions(query):
    got = extract(query)
    assert not got.must and not got.must_not

def test_merge_policies():
    llm = ConditionResult(must={"unit": ["資科"], "course_lang": ["英文"]})
    rules = ConditionResult(must={"weekday": [3]})
    assert merge_conditions(llm, rules, "rules").must == {"unit": ["資科"], "weekday": [3]}
    assert merge_conditions(llm, rules, "fill").must == {"unit": ["資科"], "course_lang": ["英文"], "weekday": [3]}

def test_load_plans_missing_qid_falls_back(tmp_path, monkeypatch):
    ...  # 規劃檔只有 r000；stage_run 對 r001 用 Plan(need=query)，不丟 KeyError
```

R 子集另外兩句（我只有週二跟週四有空、週一到週三下午都滿了）標準答案的寫法彼此不一致，不放進測試，留給 ROADMAP T3 的第二位標註者判斷。

- [ ] **Step 2: 執行確認失敗**

Run: `.venv/bin/python -m pytest -q tests/test_v5_slots.py`
Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 實作 `extract`、`merge_conditions`、`make_plans rules`，並在 `stage_run` 對缺的 qid 退回 `Plan(need=r["query"])`**

- [ ] **Step 4: 測試通過**

Run: `.venv/bin/python -m pytest -q tests/test_v5_slots.py tests/ -k "v4 or v5"`
Expected: PASS，v4 既有測試不受影響

- [ ] **Step 5: Commit**

```bash
git add src/v5/slots.py scripts/v5/make_plans.py scripts/v4/run_e2e.py tests/test_v5_slots.py
git commit -m "feat(v5): rule extraction for closed-vocabulary conditions"
```

### Task 5: 規劃器取樣投票與軟條件（B3）

**Files:**
- Create: `src/v5/vote.py`
- Modify: `src/v4/planner.py`（`plan()` 加 `temperature` 參數；`Plan.from_dict` 讀 `should`）、`src/v4/pipeline.py`（`Config.soft_weight`）、`scripts/v4/run_e2e.py`（`--soft-weight`）、`scripts/v5/make_plans.py`（`sample`、`vote` 子命令）
- Test: `tests/test_v5_vote.py`

**Interfaces:**
- Produces: `plan(query: str, model: str, temperature: float = 0.0) -> Plan`（預設行為不變）。
- Produces: `vote_conditions(samples: list[ConditionResult], min_agree: int) -> ConditionResult`。同一側同一維度同一個值出現至少 `min_agree` 次進 must／must_not；出現過但未達門檻的進 `should`（只收 must 側）。值以排序後的 tuple 比較。
- Produces: `Config.soft_weight: float = 0.0`。`soft_weight > 0` 時，符合 `plan.cond.should` 全部維度的課分數加 `soft_weight`，在偏好加分之前。
- Produces: CLI `make_plans sample --base <model> --n 3 --temperature 0.7` 寫 `data/v4/plans/<slug>.samples3.jsonl`（每列 `{"qid", "samples": [plan_row, ...]}`）；`make_plans vote --base <model> --n 3 --min-agree 2` 寫 `<slug>.vote3.jsonl`。投票檔的其他欄位（need、named、prefs、intents）取第一個解析成功的樣本。

- [ ] **Step 1: 寫失敗的測試**

```python
def C(must=None, not_=None):
    return ConditionResult(must=must or {}, must_not=not_ or {})

def test_majority_hard_minority_soft():
    s = [C({"weekday": [3], "course_lang": ["英文"]}), C({"weekday": [3]}), C({"weekday": [3]}, {"hour_range": [8, 9]})]
    v = vote_conditions(s, min_agree=2)
    assert v.must == {"weekday": [3]} and v.must_not == {} and v.should == {"course_lang": ["英文"]}

def test_failed_sample_counts_as_empty():
    s = [C({"point": 2.0}), C(), C()]
    assert vote_conditions(s, 2).must == {} and vote_conditions(s, 2).should == {"point": 2.0}

def test_from_dict_reads_should():
    p = Plan.from_dict({"need": "", "must": {}, "must_not": {}, "should": {"weekday": [3]}, "prefs": [], "intents": []})
    assert p.cond.should == {"weekday": [3]}
```

- [ ] **Step 2: 執行確認失敗**

Run: `.venv/bin/python -m pytest -q tests/test_v5_vote.py`
Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 實作 `vote_conditions`、`plan(temperature=)`、`from_dict` 的 should（用 `sanitize`）、`soft_weight`、CLI 子命令**

`stage_plan` 的輸出列加 `should`，讓投票檔可被 `load_plans` 讀回。

- [ ] **Step 4: 測試通過**

Run: `.venv/bin/python -m pytest -q tests/ -k "v4 or v5"`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/v5/vote.py src/v4/planner.py src/v4/pipeline.py scripts/v4/run_e2e.py scripts/v5/make_plans.py tests/test_v5_vote.py
git commit -m "feat(v5): planner sampling vote with soft conditions"
```

### Task 6: 指名雙路（B5）

**Files:**
- Create: `src/v5/named.py`
- Modify: `src/v4/pipeline.py`（`Config.named_dual`）、`scripts/v4/run_e2e.py`（`--named-dual`）
- Test: `tests/test_v5_named.py`

**Interfaces:**
- Consumes: `Hit`（`src/v4/pipeline.py`）。
- Produces: `fuse_named(unfiltered: list[Hit], filtered: list[Hit], is_target: Callable[[str], bool], k: int) -> list[Hit]`：先放 unfiltered 中 `is_target` 為真的課（保持原順序），再接 filtered，依 course_id 去重，取前 k。沒有任何目標時回 `filtered[:k]`。
- Produces: `Config.named_dual: bool = False`。為真且 plan 有 named_course 或 named_teacher、又有條件時，`search` 以 `use_conditions=False` 再跑一次，用 `fuse_named` 合併；`is_target` 檢查課名含 `_named_forms` 之一，且有 named_teacher 時教師欄位含該名字。`named_dual` 與 `named_skips_conditions` 同時為真時以 `named_dual` 為準。

- [ ] **Step 1: 先看資料**：在 hopelab 上（Task 7 Step 3 之後）執行 `python -m scripts.v5.significance --per-query results/v4/e2e/per_query.jsonl --pairs '[{"base":"v4_e4b_nocond","cand":"v4_e4b_merge_namedfix","metric":"mrr","group":"lookup"}]' --show 15`，把落差題的 qid 與原因記到 `docs/v5/LAB_NOTEBOOK.md`。若落差主要不是條件誤篩，停下來回報，不做 Step 2 以後。

- [ ] **Step 2: 寫失敗的測試**

```python
def H(cid): return Hit(cid, 1.0)

def test_targets_first_then_filtered():
    out = fuse_named([H("x"), H("t1"), H("t2")], [H("a"), H("t1"), H("b")], lambda c: c.startswith("t"), 4)
    assert [h.course_id for h in out] == ["t1", "t2", "a", "b"]

def test_no_target_returns_filtered():
    out = fuse_named([H("x")], [H("a"), H("b")], lambda c: False, 10)
    assert [h.course_id for h in out] == ["a", "b"]
```

- [ ] **Step 3: 執行確認失敗**

Run: `.venv/bin/python -m pytest -q tests/test_v5_named.py`
Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 4: 實作 `fuse_named` 與 `Config.named_dual`**

- [ ] **Step 5: 測試通過**

Run: `.venv/bin/python -m pytest -q tests/ -k "v4 or v5"`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add src/v5/named.py src/v4/pipeline.py scripts/v4/run_e2e.py tests/test_v5_named.py
git commit -m "feat(v5): named lookup runs beside the filtered search"
```

### Task 7: hopelab 實驗、顯著性與紀錄

**Files:**
- Create: `scripts/v5/phase1.sh`、`scripts/v5/phase1_pairs.json`、`docs/v5/LAB_NOTEBOOK.md`、`results/v5/`（`significance.md`、`planner_errors.json`、`e2e/scores.json`、`e2e/per_query.jsonl`、`e2e/*.meta.json`）
- Modify: `docs/v5/ROADMAP.md`（階段 1 狀態）

**Interfaces:**
- Consumes: Task 1–6 的全部 CLI。

- [ ] **Step 1: 建 v5 目錄並同步程式**

```bash
ssh hopelab 'cd ~/workspace/code/nccu-course && test -d v5 || cp -a v4 v5'
rsync -a --exclude .venv --exclude data --exclude results --exclude logs --exclude .claude ./ hopelab:~/workspace/code/nccu-course/v5/
ssh hopelab 'cd ~/workspace/code/nccu-course/v5 && .venv/bin/python -m pytest -q tests/ -k "v4 or v5"'
```

Expected: 全部 PASS。

- [ ] **Step 2: 執行 Task 1 Step 5 的彙總比對**（在 v5 目錄、`--out-dir results/v4/e2e`）

- [ ] **Step 3: 重算 v4 結論的 CI**

Run: `.venv/bin/python -m scripts.v5.significance --per-query results/v4/e2e/per_query.jsonl --out results/v5/significance_v4.md`
Expected: 9 列比較，每列有 n 與 CI。

- [ ] **Step 4: 規劃錯誤歸因**

Run: `.venv/bin/python -m scripts.v5.planner_errors gemma4:e4b gemma4:12b gemma4:31b-cloud`
Expected: 印出各維度錯誤數與封閉維度佔比，寫入 `results/v5/planner_errors.json`。

- [ ] **Step 5: 寫 `scripts/v5/phase1.sh` 並背景執行**

內容依序：產生規劃變體（e4b、12b 各做 `rules_rules`、`rules_fill`、`samples3`、`vote3`，以及 `rules_fill` 之後再投票的 `rules_fill_vote3`：先對樣本套規則再投票）；把 `v4s_g12b_merge_namedfix`、`v4s_e4b_merge_namedfix` 的 runs 複製到 `results/v5/e2e/`；跑下表的系統；`judge --out-dir results/v5/e2e --workers 4`；`score --out-dir results/v5/e2e`；`score_planner` 對所有新規劃檔。所有 run 共用 `--struct --encoder e5-large-instruct --reranker qwen3-rerank-0.6b --merge`。

| 名稱 | --planner | 其他參數 |
|---|---|---|
| v5_g12b_rules | gemma4_12b.rules_rules | --named-fix |
| v5_g12b_fill | gemma4_12b.rules_fill | --named-fix |
| v5_g12b_vote | gemma4_12b.vote3 | --named-fix --soft-weight 0.2 |
| v5_g12b_dual | gemma4:12b | --named-dual |
| v5_g12b_all | gemma4_12b.rules_fill_vote3 | --named-dual --soft-weight 0.2 |
| v5_e4b_* | 同上換 gemma4_e4b | 同上 |

Run: `ssh hopelab bash ~/workspace/code/nccu-course/v5/scripts/v4/bg.sh phase1 bash scripts/v5/phase1.sh`
Expected: `logs/phase1.out` 最後一行 `PHASE1 DONE`。

- [ ] **Step 6: 顯著性**

比較：每個 v5 系統對同規劃器的 `v4s_*_merge_namedfix`，指標 `ndcg_class`／ALL、`ndcg_class`／has_cond、`mrr`／lookup、`p_cond`／has_cond。

Run: `.venv/bin/python -m scripts.v5.significance --per-query results/v5/e2e/per_query.jsonl --pairs scripts/v5/phase1_pairs.json --out results/v5/significance.md`

- [ ] **Step 7: 取回結果、寫紀錄**

`rsync` 取回 `results/v5/`（不含 runs）。`docs/v5/LAB_NOTEBOOK.md` 寫每個變體的結果、CI、是否達 ROADMAP §5 的標準，以及 Task 6 Step 1 的逐題觀察。ROADMAP 標記階段 1 完成，並依結果決定 B1 用哪個 policy 進入後續階段。

- [ ] **Step 8: Commit**

```bash
git add scripts/v5/phase1.sh scripts/v5/phase1_pairs.json results/v5 docs/v5
git commit -m "feat(v5): phase 1 experiments, significance and notebook"
```
