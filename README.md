# FlashNote AI — 極速手機錄音逐字稿・繁中翻譯・AI 總結 PWA

專為手機單手錄音打造的純前端靜態 PWA 網頁應用，透過 **Gemini Transcribe Live 1**（16kHz PCM WebSocket 直連串流）、**Gemini 3.5 Flash-Lite**（`thinkingLevel: MINIMAL` 背景平行逐句翻譯）與 **Gemini Helium**（`thinkingLevel: LOW` 串流重點摘要與 AI 追問），無論 **10 秒隨手筆記**或 **30 分鐘以上長會議**，皆可在**按下停止後 5 秒內**完成：

1. **忠實原音逐字稿（Verbatim）**：附 `[MM:SS]` 時間戳記、開頭 0ms 預緩衝零掉字、每 9 分 15 秒自動無縫熱切換突破 Live API 單次 10 分鐘上限。
2. **完整繁體中文逐句對照翻譯**：邊錄邊在背景逐句翻譯並自動去贅詞順句，按下停止無需重頭翻全文。
3. **結構化重點總結與錄音內容 AI 追問**：統一產出「主要重點／細節整理／專有名詞」三段式結構化摘要，並可針對錄音內容連續追問細節。
4. **純文字本機儲存（IndexedDB）**：不保留肥大音檔以節省手機空間，支援全文秒搜、一鍵複製、手機原生分享選單（直傳 LINE／備忘錄）與下載 Markdown。
5. **本地 VAD 靜音省流 ＋ 雙模式切換（極速逐字／超省額度）**：內建 600ms 預緩衝與動態底噪門檻自動跳過靜音空檔；可一鍵切換「⚡ 極速逐字」（Live 逐字跳動，省 25%～45% 音訊 Token）與「🌱 超省額度」（本地斷句＋Flash-Lite 單次合併轉譯，省約 80% 額度）。

---

## 本機開發與測試

```bash
npm install
npm run test     # 執行單元與管線測試
npm run lint     # 執行 Oxlint 靜態檢查
npm run build    # 產出生產環境靜態 PWA 至 dist/
npm run dev      # 啟動本機開發伺服器
```

## Gemini 模型設定與環境變數

本專案所有模型 ID、API 版本（`v1beta`）與客戶端初始化皆集中管理於 [geminiConfig.ts](src/config/geminiConfig.ts)，預設採用 Google Gemini API 穩定（GA）高效能模型：

- `VITE_GEMINI_LIVE_TRANSCRIBE_MODEL`（預設：`gemini-transcribe-live-1`）：即時 WebSocket 串流語音逐字稿（Live 模式）。
- `VITE_GEMINI_BATCH_TRANSCRIBE_MODEL`（預設：`gemini-transcribe-1`）：單段 WAV 補轉與離線／匯入音訊完整逐字轉錄。
- `VITE_GEMINI_FAST_MODEL`（預設：`gemini-3.5-flash-lite`）：低延遲平行翻譯與 Eco 超省額度轉譯。
- `VITE_GEMINI_SUMMARY_MODEL`（預設：`gemini-helium`）：結構化重點摘要與多輪 AI 追問。
- `VITE_GEMINI_API_VERSION`（預設：`v1beta`）：Gemini Live 與 Transcribe 模型所需 API 版本。

如需於本機開發覆寫模型設定，可複製 `.env.example` 為 `.env.local`。基於純前端安全考量，正式環境請讓使用者於應用程式內「設定」填入個人 Gemini API Key，切勿將真實 API Key 寫入公開建置環境變數。

---

## 一鍵免費部署至 GitHub Pages（取得手機 HTTPS 網址）

手機瀏覽器啟用麥克風強制要求 **HTTPS** 網址。專案已內建 [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml) 與相對路徑設定 `base: './'`：

1. 在 GitHub 建立一個新 Repository（公開或私有皆可，若為免費帳號建議設為 Public 以免費啟用 GitHub Pages）。
2. 到該 Repository 的 **Settings → Pages → Build and deployment**，將 **Source** 選為 **GitHub Actions**。
3. 將本目錄推送至 `main` 分支：
   ```bash
   git init
   git add .
   git commit -m "feat: initial FlashNote AI mobile PWA"
   git branch -M main
   git remote add origin https://github.com/<你的帳號>/<你的專案名稱>.git
   git push -u origin main
   ```
4. 約 40 秒後 GitHub Actions 部署完成，即可用手機打開 `https://<你的帳號>.github.io/<你的專案名稱>/`：
   - **iPhone (Safari)**：點擊底部「分享」圖示 → **加入主畫面**。
   - **Android (Chrome)**：點擊右上角選單 → **安裝應用程式 / 加到主畫面**。
   - 首次開啟點擊右上角「設定」貼上你的 [Google AI Studio Gemini API Key](https://aistudio.google.com/apikey)（僅儲存於你自己的手機本機瀏覽器 `localStorage`）。
