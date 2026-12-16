# HW2｜Chicago 共享單車需求分析

物聯網與大數據策略課程作業 2。分析芝加哥 Divvy 共享單車的借還車紀錄，對站點做分群，並預測各站點的淨需求。

**網頁報告**：https://ben806348-creator.github.io/bicycle_sharing/

## 檔案

| 檔案 | 說明 |
|---|---|
| `index.html` | 網頁報告 |
| `sharingbike.ipynb` | 分析與建模程式 |
| `sharingbike.md` / `sharingbike.pdf` | 報告原稿與 PDF |
| `test.ipynb` | 測試用筆記本 |
| `*.png` | 報告與分析圖表（EDA、站點分群、K-means 評估、模型比較、淨需求） |

## 資料來源

- Kaggle：Chicago Divvy Bicycle Sharing Data — https://www.kaggle.com/datasets/yingwurenjian/chicago-divvy-bicycle-sharing-data

原始資料 `data.csv` 約 2GB，超過 GitHub 單檔上限，壓縮後放在 Releases：https://github.com/ben806348-creator/bicycle_sharing/releases/tag/data-v1 （下載 `sharingbike_data.zip` 解壓到 repo 根目錄）
