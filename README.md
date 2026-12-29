# AI 線上客服系統

使用 Streamlit 查詢製造業問答。輸入文字或用麥克風提問，系統會將問題轉成 512 維向量，找出問答庫裡最相近的回答。可在對話中按「朗讀答案」收聽結果。

## 本機啟動

在 Windows PowerShell 切換到專案目錄。本專案已在 Python 3.13 環境測試。

```powershell
Set-Location D:\qa-pro
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run main.py --server.address 127.0.0.1 --server.port 8502 --theme.base light
```

開啟 [本機客服頁面](http://127.0.0.1:8502)。8502 與原有的資料表結構測試頁使用的 8501 分開。

## 部署作品集展示網站

1. 在 GitHub 建立儲存庫，將 `main.py`、`requirements.txt`、`README.md`、`qa_512.csv` 和 `.gitignore` 放在儲存庫根目錄。使用公開儲存庫前，請確認問答內容可以公開。
2. 登入 [Streamlit Community Cloud](https://share.streamlit.io/)，選擇要部署的 GitHub 儲存庫與分支，並將主程式設定為 `main.py`。可在進階設定選擇 Python 3.13，與本機已測試版本一致。
3. 使用預設的本機 CSV 模式時，部署不需要設定 Supabase Secrets。部署完成後，把平台提供的 `https://…streamlit.app` 網址放到作品集的「線上展示」連結。

## 文字與語音查詢

1. 輸入問題或點選一個常見問題。想用語音時，將文字欄留空，按麥克風錄製最多 30 秒。第一次使用時，請在瀏覽器允許麥克風權限。
2. 按「送出查詢」。有輸入文字時優先使用文字。語音查詢會先辨識中文，辨識出的繁體文字會顯示在對話氣泡中。
3. 查看最相近的回答，也可展開其他相近問答。按「朗讀答案」播放主要回答，按「停止」結束。

首次使用文字或語音查詢時，程式可能需要透過網路下載相應的向量模型或 Whisper 語音模型。錄音交由執行 Streamlit 的電腦進行辨識。答案朗讀使用瀏覽器的語音合成，語音音色與中文支援視瀏覽器和系統而定。若部署至其他主機，請使用 HTTPS 讓瀏覽器允許錄音。

## 問答來源

本機預設讀取 `qa_512.csv`。此檔案含 300 筆問答，欄位為 `id`、`question`、`answer` 和 `embedding`。可直接使用現有檔案。

要改用已匯入的 Supabase `public.qa_512`，在專案的 `.env` 設定 **Connect → Session pooler** 的 PostgreSQL 連線字串。

```dotenv
QA_DATABASE_URL="貼入完整的 PostgreSQL 連線字串"
```

連線字串包含密碼，請妥善保管 `.env`。程式會透過 SSL 使用唯讀交易查詢，資料庫帳號需要具備該表的讀取權限。

## 查詢方式

- 使用 `BAAI/bge-small-zh-v1.5`，與現有 CSV 的問題向量使用同一模型和編碼方式。
- 以餘弦相似度排序，最多回傳三筆。低於門檻的結果會略過。相似度是向量分數，不能視為答對的機率。
- 回答取自既有問答。此模型僅供展示，實際作業請依廠內核准文件及權責人員指示執行。
