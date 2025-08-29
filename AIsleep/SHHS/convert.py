import pandas as pd

# 读取 Excel 文件
df = pd.read_excel(r"AIsleep\data\shhs-feature.xlsx")

# 保存为 CSV 文件
df.to_csv(r"AIsleep\data\shhs-feature.csv", index=False, encoding="utf-8")
