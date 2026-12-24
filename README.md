# 生統數據分析與投稿級繪圖網站

## GitHub Pages（不需部署 Python 伺服器）

GitHub Pages 上的統計檢定、Seaborn 繪圖、Kaplan-Meier 與 Cox 分析會透過 Pyodide 在使用者的瀏覽器執行，不需要 Render 或其他 Python API 服務。

- 第一次執行分析時，瀏覽器會從 CDN 載入 Pyodide 和所需的 Python 套件，請保持網路連線。
- 資料只在使用者的瀏覽器記憶體中處理，不會傳送到 Python 伺服器。
- 網站不內建資料集；開啟後請自行上傳 Excel 或 CSV。研究資料檔不納入 GitHub Pages 發布。
- 載入完成後，統計分析方法包含描述統計、單一樣本 t 檢定、兩獨立組與配對樣本比較、多組比較、類別關聯、Pearson／Spearman 相關、常態性檢定及 ROC；Seaborn 圖表、Kaplan-Meier 與 Cox 分析也都在瀏覽器執行。
- 若 Excel／CSV 將尺度變數匯入為文字，可在「描述統計」、「有母數／無母數檢定」或「存活分析」分頁的「資料欄位型態」設定為「尺度數值」；設定會同步套用至統計分析、Seaborn 繪圖與存活分析，也可改回「自動判定」。無法轉成數字的非空值會在分析時略過並顯示筆數。
- 統計檢定與存活分析分頁都提供欄位型態設定與尺度變數分組入口。尺度數值可用自訂切點、等寬區間或等人數分位數建立類別分組欄位；可自訂組別名稱或使用自動區間名稱。產生的欄位會保留在資料明細中，可作為統計檢定、圖表及 Kaplan-Meier／Cox 分析變數；在存活分析分頁建立的分組會置頂，並自動選為 KM 分組及唯一 Cox 協變數，頁面會明確顯示新欄位名稱與組別，且後續更新欄位清單時保留 Cox 勾選。原始尺度欄位不會被修改。分位數分組遇到大量相同值時，實際組數可能少於設定值。
- 主分頁列將統計分析拆分為「描述統計」、「有母數／無母數檢定」與「卡方檢定」三個獨立入口；每個分頁只顯示對應方法與欄位設定。方法包含摘要與常態性檢定、t／Welch／Mann–Whitney／Wilcoxon／ANOVA／Kruskal–Wallis／Pearson／Spearman／ROC，以及 Pearson 卡方、Yates 校正與 Fisher 精確檢定。
- 兩獨立組比較提供 Welch／Student t-test 與 Mann–Whitney U；配對比較提供配對 t-test 與 Wilcoxon 符號等級檢定；多組比較提供單因子／Welch ANOVA、Kruskal–Wallis 與事後比較。
- 「交接報告」分頁會彙整本次資料集載入後所有成功執行的統計檢定、Seaborn 繪圖、Kaplan-Meier 與 Cox 分析結果及圖表，連同資料概況與每次執行時的篩選條件，並可下載含內嵌圖表的 Markdown 或列印／另存 PDF。網站會依各項結果在瀏覽器本機自動產生交接敘述；使用者可編輯內容，或按「依分析結果重新生成」恢復自動摘要，也可補上研究摘要、待辦與注意事項。後續待辦及限制／注意事項欄位可留白，留白時不會在報告中顯示相應區塊。分析紀錄只保留在目前瀏覽器工作階段，重新載入網站或更換資料集後會清空。

網站網址：

<https://madeleine52211218-wq.github.io/made1234/>

GitHub Pages 從 `main` 分支根目錄發布 `index.html`。一般使用不需要額外部署 Python 引擎。

## 本機執行（可選）

如果想在本機執行傳統 Python HTTP 伺服器而非瀏覽器內的 Pyodide：

```bash
python3 app.py
```

或雙擊 `start-biostat.command`。這不是 GitHub Pages 使用的必要步驟。
