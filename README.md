# 生統數據分析與投稿級繪圖網站

## GitHub Pages 與 Python 引擎

GitHub Pages 只能託管 HTML、CSS、JavaScript，不能執行 `app.py` 的 SciPy、Statsmodels、Seaborn 或 Lifelines 計算。因此，部署到 GitHub Pages 後：

- 總覽儀表板可離線使用。
- 統計檢定、繪圖與存活分析需要另外部署 Python 引擎。

推送到 `main` 分支後，GitHub Actions 會自動部署 `index.html`。網站網址：

<https://madeleine52211218-wq.github.io/made1234/>

## 部署 Python 引擎

1. 登入 Render（https://render.com）。
2. 選擇 **New > Blueprint**，連接本 GitHub 倉庫。
3. Render 會讀取 `render.yaml`，部署 `app.py`。
4. 部署完成後取得類似 `https://biostat-analysis-api.onrender.com` 的網址。
5. 開啟 GitHub Pages 網站，在「尚未偵測到本機 Python 生統引擎」提示中填入網址並點擊「儲存並連線」。

本機執行：

```bash
python3 app.py
```

或雙擊 `啟動生統網站.command`。
