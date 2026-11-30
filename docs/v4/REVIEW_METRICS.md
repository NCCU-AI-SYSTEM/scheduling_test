# 課程評價指標(review metrics)

把歷屆學生的期末評價整理成每門課六個面向的分數。和 `scripts/v4/extract_aspects.py`(每門課一次
呼叫、讀最近 40 則)不同，這裡**每則評價各自標註**,再依課程合併，所以所有評價都會用到。

程式：`src/v4/review_metrics/`,指令：`scripts/v4/review_metrics.py`,測試:`tests/test_v4_review_metrics.py`。

## 流程

```
評價(legacy pg_dump 101-1..114-1 + NCCUCourse 1151.db 的 114-2)
  │  過濾無內容評價(「無」「謝謝老師」…)
  ▼
逐則標註(LLM,一次 20 則,每則 6 個值)           annotations_<prompt版本>_<model>.jsonl
  ▼
依課程家族合併(同課名 + 同老師，跨學期)          metrics_<prompt版本>_<model>.jsonl
  ▼
查詢：新學期的課 → (課名, 老師) → 讀出分數           aggregate.lookup / `show`
```

標註和合併都是預處理;查詢只讀 metrics 檔。

## 六個面向

| 面向 | 欄位 | 值 | 說明 |
|---|---|---|---|
| 教學清晰 | `clarity` | -2..2 | 講解清楚、有條理;進度節奏 |
| 課程收穫 | `value` | -2..2 | 學到東西、實用、內容深度 |
| 內容難度 | `difficulty` | 1/2/3 | 內容與考題本身難易(描述，不是好壞) |
| 課業負擔 | `workload` | 1/2/3 | 作業、報告、考試的量與時間(描述，不是好壞) |
| 規劃與評量 | `assessment` | -2..2 | 大綱與進度規劃、評分標準、給分公平 |
| 教學投入 | `engagement` | -2..2 | 用心、熱忱、有趣、帶互動;停課、敷衍為負 |

沒提到的面向是 `null`;`0` 是「有提到但褒貶參半」。完整規則在 `src/v4/review_metrics/prompt.py`,
改了就要升 `PROMPT_VERSION`(目前 v2)。

## 輸出格式(省 token)

endpoint 每秒只生成約 3.5 個 token,輸出長度就是成本。所以每則評價只回一列固定順序的 6 個值:

```json
{"rows": [[1, null, null, 3, null, 1], [null, 2, null, null, null, null]]}
```

- 順序：`[clarity, value, difficulty, workload, assessment, engagement]`,一則約 15–20 token
- 型別由 `schema.Row` 定義(每個位置是 `Literal[-2..2]` 或 `Literal[1,2,3]` 或 null),pydantic 驗證;
  列數不等於評價則數時用 `ModelRetry` 要求重答
- 預設 `native` 模式：schema 放在 `response_format`,由伺服器在生成時約束(Ollama grammar),
  模型寫不出不合格的 JSON,少一次重答就少幾分鐘
- 不讓 LLM 抄原文(evidence):代表性評價由合併階段直接從原文挑選

## 合併公式

同一家族、同一面向，只算有提到該面向的評價:

    score = (Σ wᵢ·sᵢ + k·μ) / (Σ wᵢ + k)      wᵢ = 0.5 ** (年數ᵢ / 半衰期)

- 半衰期預設 3 年：越舊的評價權重越低，但不會直接丟掉
- μ 是全部資料該面向的平均,k(預設 3)決定提到次數少的課往平均拉多少
- 提到次數少於 3 則時 `score` 為 null,但仍保留次數、分布與原文片段
- 面向之間不加權、沒有總分

每個面向輸出 `score`、`raw_mean`、`mentions`、`mention_rate`、`dist`,以及正反兩端各 2 則
`evidence`:分數最極端、其次最新、再其次最短的評價原文(超過 120 字截斷)。

## 指令

環境變數 `V4_OPENAI_BASE_URL`、`V4_OPENAI_API_KEY`(可寫在 `.env`)。

```bash
python -m scripts.v4.review_metrics stats    --legacy-sql <academic.sql> --db <1151.db> --offered-in <1151.db>
python -m scripts.v4.review_metrics annotate --legacy-sql <academic.sql> --db <1151.db> --offered-in <1151.db> \
    --model qwen3.8:27b [--sample-families 30] [--workers 4]
python -m scripts.v4.review_metrics aggregate --annotations data/v4/review_metrics/annotations_v2_qwen3.8_27b.jsonl --as-of 1151
python -m scripts.v4.review_metrics show --metrics data/v4/review_metrics/metrics_v2_qwen3.8_27b.jsonl \
    --db <1151.db> --course-id 1151000348011
```

`show` 預設只輸出六個面向加權後的分數(提到少於 3 則顯示 `-`);加 `--detail` 才列出提到次數、分布與原文。
`label --text "…"` 標註一則評論並印出模型輸出;`explain --aspect clarity` 列出某門課某個面向的計算過程。

- `annotate` 可以中斷後重跑，已標過的評價(同 id、同內容、同 prompt 版本)不會重送
- 失敗的批次寫在 `*.errors.jsonl`,下次執行會重試
- `--output-mode native|tool|prompted`(預設 native)依 endpoint 支援的結構化輸出方式選擇
- 請求預設用串流(`--no-stream` 關閉):Cloudflare 會切斷 120 秒內沒有回應的非串流請求
- OpenAI SDK 的自動重試關閉：逾時的請求仍在伺服器上生成，重試只會多排一份工作
- `--extra-body` 預設 `{"reasoning_effort": "none"}`,關掉推理模型的思考以加快速度
- `data/v4/review_metrics/` 不進 git:內容引用評價原文，受 NCCUCourse `DATA_LICENSE` 限制

## 資料量(115-1 有開的課)

1,443 個家族、90,814 則有內容的評價(101-1..114-2),約 4,541 批。以每批約 400 輸出 token、
3.5 token/s 估計，一批約 2 分鐘，全部約 6–7 天(伺服器 `OLLAMA_NUM_PARALLEL=1`,無法平行)。

## 還沒做

- 人工標註約 300 則當 gold,計算 LLM 與人工的一致性(各面向 F1、加權 kappa)
- 與學校教學意見總分的相關、跨學期穩定度
- 接進 `src/v4/aspects.py` / 查詢流程(目前兩套分數尺度不同，尚未替換)
