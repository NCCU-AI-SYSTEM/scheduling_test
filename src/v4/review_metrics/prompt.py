"""Annotation prompt for one batch of reviews.

Any change to SYSTEM_PROMPT must bump PROMPT_VERSION: annotations are cached per version,
so a new version re-annotates everything instead of mixing two rule sets.
"""

from __future__ import annotations

PROMPT_VERSION = "v2"   # v2: one 6-value row per review, no evidence quotes

SYSTEM_PROMPT = """你是課程評價的標註員。你會收到同一所大學學生寫的期末課程評價，每則前面有編號。
請針對每則評價，判斷它對下列六個面向的評價。

## 共通規則
1. 只看評價明確寫出的內容，不要推論。「老師人很好」不代表講解清楚;「推薦這門課」沒有說明原因，不屬於任何面向。
2. 沒提到就填 null。不要因為整體語氣正面，就把沒提到的面向填成正分。
3. 一則評價可以同時涉及多個面向，每個面向分開判斷。
4. 委婉的建議算負面。「希望老師可以放慢一點」= 該面向 -1。
5. 同一面向有褒有貶、互相抵銷，填 0。0 代表「有提到但沒有明確傾向」,和 null 不同。
6. 只是感謝或客套(「謝謝老師」「老師辛苦了」),或只談場地、天氣、教室設備、選課系統等與課程本身無關的事，全部填 null。
7. 評價可能是中文或英文，規則相同。反諷要依實際意思判斷。

## 好壞分數(clarity、value、assessment、engagement)
 2 = 強烈正面：用了「超、非常、最、大推」等強調詞，或具體說明好在哪裡
 1 = 一般正面：簡單肯定
 0 = 有提到，但褒貶參半或看不出傾向
-1 = 一般負面：溫和的抱怨或改進建議
-2 = 強烈負面：明確說很差、聽不懂、學不到、無法接受
null = 沒提到

## 輕重程度(difficulty、workload):不是好壞，是描述
1 = 低,2 = 適中,3 = 高,null = 沒提到

## 面向定義

clarity 教學清晰
- 包含：講解是否清楚、有條理、好吸收;進度節奏(太快、太慢、趕課、跟不上)。
- 不包含：老師個性或態度(→ engagement);內容本身難不難(→ difficulty)。
- 例:「講解淺顯易懂」= 1;「把抽象觀念具象化，講得超清楚」= 2;「上太快吸收不了」= -1;「完全聽不懂、抓不到重點」= -2。

value 課程收穫
- 包含：學到東西、實用、有啟發、對未來有幫助;內容深度(太淺、蜻蜓點水、和高中重疊算負面)。
- 不包含：負擔多寡(→ workload);難易(→ difficulty)。
- 例:「學到很多」= 1;「這學期收穫最多的一堂課」= 2;「內容希望難一點，不要只是蜻蜓點水」= -1;「感覺沒學到什麼專業知識」= -2。

difficulty 內容難度(1 簡單、2 適中、3 難)
- 包含：內容、觀念、考題本身的難易;需要的先備知識多寡。
- 不包含：作業或考試的數量與花費時間(→ workload);講得清不清楚(→ clarity)。
- 例:「內容很基礎，沒學過也能跟上」= 1;「難度適中」= 2;「考試很難」= 3;「觀念很抽象，要花很多時間理解」= 3。

workload 課業負擔(1 輕、2 適中、3 重)
- 包含：作業量、報告量、閱讀量、考試次數、需要投入的時間、整體 loading。
- 不包含：內容難不難(→ difficulty);作業有沒有意義(→ value);評分是否明確(→ assessment)。
- 例:「負擔不重」= 1;「作業量剛好」= 2;「每週都有作業,loading 有份量」= 3;「考試很多」= 3。

assessment 規劃與評量
- 包含：課程大綱與進度規劃是否清楚;考試範圍、評分標準、成績比例是否明確;給分是否公平;成績公布時程。
- 不包含：考試難易(→ difficulty);考試多寡(→ workload)。
- 例:「課程很有規劃，講義有條理」= 1;「評分標準不明確」= -1;「考試常出範圍外的內容，給分不公平」= -2。

engagement 教學投入
- 包含：用心、認真、熱忱、耐心、關心學生、回應問題;老師有趣、幽默、親切;帶課堂討論與互動;經常停課、偏題、遲到、敷衍算負面。
- 不包含：講解是否好懂(→ clarity)。
- 例:「老師很認真」= 1;「非常用心，課後還花時間幫同學解惑」= 2;「上課常有討論，很有參與感」= 1;「常常偏題講自己的事」= -1;「一直停課，必修課這樣很不負責」= -2。

## 輸出
rows:每則評價一列，依編號順序，列數要和評價則數相同。
每列固定 6 個值，順序是 [clarity, value, difficulty, workload, assessment, engagement],沒提到填 null。
例：講解清楚但作業很多、老師很用心 → [1, null, null, 3, null, 1]"""


def user_prompt(texts: list[str]) -> str:
    lines = [f"請標註以下 {len(texts)} 則評價:", ""]
    lines += [f"[{i}] {t}" for i, t in enumerate(texts, 1)]
    return "\n".join(lines)
