# 自動干預建議 MVP 展示

此 MVP 直接整合在原有 `frontend/` 的「自動干預建議」頁面，不是另一套前端。

## 啟動

```powershell
cd C:\FakeNews_IDS_Project
docker compose up -d db
venv\Scripts\python.exe backend\dev_server.py
```

另開終端執行前端：

```powershell
cd C:\FakeNews_IDS_Project\frontend
npm run dev
```

Bluesky 當地模型須由本機 `venv` 載入；Docker 後端的套件版本不同，不支援這項評分。

進入首頁後點選「自動干預建議」。頁面提供三種模式：

- `真實決策`：後端 Agent 已經完成並存檔的決策。
- `真實事件預覽`：使用雷達收集到的真實 Bluesky 事件內容與互動量，用透明的前端規則預覽 Soft / None；點選可進入真實傳播圖、RF 與查證頁面。
- `合成流程示範`：不需後端的 Hard / Medium / Soft / None 完整流程示範。

在「真實事件預覽」開啟任一雷達事件後，右側另有「真實政策決策 MVP」。按下「產生真實介入建議」會執行：

```text
當下可觀察的 Bluesky 回覆樹
        ↓
Bluesky 當地 RF（8 個截止點前的特徵；未校準的同時間點排序分數）
        ↓
Verification Agent（查找支持／反駁核心主張的證據）
        ↓
固定規則政策（排序分數 × 查證權重 × 當下已釋出配額）
        ↓
保存並顯示 Hard／Soft／None／Deferred 建議
```

此按鈕需要後端、資料庫與本機 Ollama/查證工具可用。它是單一貼文的手動觸發 MVP；背景排程則依固定規則在同一事件、同一時間點比較候選，只讀查證快取，不呼叫 LLM。LLM 仍用於手動查證與單篇覆核。

## 展示內容

- 當地模型排序分數與截止點前的 8 個輸入值
- Verification Agent 的證據狀態
- Hard / Soft / None / Deferred 政策建議
- 模擬介入強度與決策理由

真實事件預覽卡片的介入層級仍是前端預覽規則；只有事件詳細頁中按下「產生真實介入建議」後顯示的結果，才來自後端 RF、查證 Agent 與確定性政策的完整 MVP 路徑。合成流程資料會明確標示為模擬案例。所有模式都不會實際刪文、隱藏內容或調整平台曝光。
