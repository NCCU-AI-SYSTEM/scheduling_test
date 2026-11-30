# data/v4

| 路徑 | 內容 | 進 git | 誰用 |
|---|---|---|---|
| `course_struct.db` | 執行期資料：課程、時段、限制、評分、別名、系所、面向、向量。由 `prepare_semester` 或 `build_structured` 加 `build_runtime` 產生 | 否 | 搜尋、評估 |
| `staging/<學期>/` | `prepare_semester` 的輸出與報告，通過門檻才取代上面的檔案 | 否 | `prep.release` |
| `archive/` | 上線過的舊 `course_struct.db` | 否 | 回溯 |
| `unit.json` | 選課系統的系所樹（學院、學制、代碼） | 是 | 身分解析 |
| `nccu_units.tsv` | 校方單位代碼表 | 是 | 身分解析 |
| `aliases_all.tsv` | 課名與縮寫對照的完整匯出，說明在 `docs/v4/aliases.md` | 是 | 人工檢視 |
| `structured_cache/` | LLM 補抽結果，依輸入文字快取；重建時不必再呼叫模型 | 是 | `build_structured` |
| `structured_audit/` | 結構化抽取的抽樣與覆蓋率檢查 | 是 | `verify_structured` |
| `rset/` | R 子集 176 題的題目與人工規劃標準答案 | 是 | `run_e2e` |
| `calibration/` | 評審校準的人工標註 | 是 | `calibration_kappa` |
| `eligibility/` | 修課資格的標準答案與資料 | 是 | `eligibility_bench` |
| `llm_bench/` | 小模型測試題 | 是 | `llm_bench` |
| `query_bank_forum.jsonl` | 論壇來源的問句 | 是 | `build_eval_v4` |

## 資料來源

所有課程資料都來自政大選課系統與教學評鑑的公開頁面，由 NCCUCourse 爬蟲抓取（網址細節見 `NCCUCourse/SPECS.md`），可以回到原頁面核對。

| 表 | 內容 | 來源 | 需要登入 |
|---|---|---|---|
| COURSE | 課程、大綱、授課方式比例、評分方式、備註 | `es.nccu.edu.tw/course` 公開頁面 | 否 |
| RATE | 歷屆教學評鑑的學生意見，每則帶 teacherId | `newdoc.nccu.edu.tw/teaschm/{學期}/statistic.jsp` 公開頁面 | 否 |
| TEACHER | 教師 ID 與姓名的對照 | 選課系統的課程追蹤功能；舊學期另由兩份舊 JSON 合併 | 是，學生帳號 |
| RESULT | 選課人數與上限 | 本機 CSV 再以公開 API 補欄位；CSV 的出處 SPECS 沒有寫 | 否 |

授課方式比例與評分方式是老師自己填的，只能當參考（使用者，2026/11/30）。TEACHER 缺 289 個 RATE 裡出現的教師 ID（46,162 則評鑑）；v5-fixes 分支的歷屆評鑑比對老師時，對不到姓名的改看那次開課的授課老師欄位。

原始爬蟲檔 `data/1142.db` 是指到 NCCUCourse 的 symlink，約 300 MB。全人匯出檔 `data/exportStudentData.json` 有真實個資，已被 `.gitignore` 排除，不能提交。
