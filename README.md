# 生統數據分析與投稿級繪圖網站

## GitHub Pages（不需部署 Python 伺服器）

GitHub Pages 上的統計檢定、Seaborn 繪圖、Kaplan-Meier 與 Cox 分析會透過 Pyodide 在使用者的瀏覽器執行，不需要 Render 或其他 Python API 服務。

- 第一次執行分析時，瀏覽器會從 CDN 載入 Pyodide 和所需的 Python 套件，請保持網路連線。
- 資料只在使用者的瀏覽器記憶體中處理，不會傳送到 Python 伺服器。
- 載入完成後，描述統計、Welch t-test、ANOVA、卡方、相關分析、ROC、Seaborn 圖表、Kaplan-Meier 與 Cox 分析都在瀏覽器執行。

網站網址：

<https://madeleine52211218-wq.github.io/made1234/>

GitHub Pages 從 `main` 分支根目錄發布 `index.html`。一般使用不需要額外部署 Python 引擎。

## 本機執行（可選）

如果想在本機執行傳統 Python HTTP 伺服器而非瀏覽器內的 Pyodide：

```bash
python3 app.py
```

或雙擊 `start-biostat.command`。這不是 GitHub Pages 使用的必要步驟。
