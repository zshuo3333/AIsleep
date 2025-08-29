# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns

# # 1. 读取CSV文件
# file_path = "AIsleep\data\merged_feature.csv"  # 替换为你的CSV文件路径
# df = pd.read_csv(file_path)

# # 2. 指定要分析的两列（假设分析 'age' 和 'disease'）
# column_x = "nsrr_bmi"      # 连续变量（如年龄）
# column_y = "cfs-osa"  # 分类变量（如是否患病，0/1）

# # 3. 检查列是否存在
# if column_x not in df.columns or column_y not in df.columns:
#     raise ValueError(f"列名 '{column_x}' 或 '{column_y}' 不存在于CSV文件中！")

# # 4. 绘制分布图（可选类型：boxplot, histogram, violinplot）
# plot_type = "boxplot"  # 可选：boxplot, histogram, violinplot
# plt.figure(figsize=(8, 6))

# if plot_type == "boxplot":
#     # 箱线图（按患病分组显示年龄分布）
#     sns.boxplot(x=column_y, y=column_x, data=df)
#     plt.title(f"Boxplot of {column_x} by {column_y}")
# elif plot_type == "histogram":
#     # 直方图（按患病分组叠加显示）
#     sns.histplot(data=df, x=column_x, hue=column_y, kde=True, alpha=0.5)
#     plt.title(f"Histogram of {column_x} by {column_y}")
# elif plot_type == "violinplot":
#     # 小提琴图（显示分布密度）
#     sns.violinplot(x=column_y, y=column_x, data=df)
#     plt.title(f"Violin Plot of {column_x} by {column_y}")

# plt.xlabel(column_y)
# plt.ylabel(column_x)

# # 5. 自动保存图片
# output_path ="AIsleep\picture\\"+f"{column_x}_vs_{column_y}_{plot_type}.png"
# plt.savefig(output_path, dpi=300, bbox_inches="tight")
# print(f"图片已保存至: {output_path}")

# # 显示图形（可选）
# plt.show()



# import pandas as pd
# import seaborn as sns
# import matplotlib.pyplot as plt

# # 1. 读取CSV文件（替换为你的文件路径）
# file_path = "AIsleep\data\merged_feature.csv"   # 修改为你的CSV文件路径
# df = pd.read_csv(file_path)

# # 2. 指定要分析的两列（修改为你的列名）
# column1 ="nsrr_sex"   # 第一列（如性别）
# column2 = "cfs-osa"  # 第二列（如患病状态，0/1）

# # 3. 检查列是否存在
# if column1 not in df.columns or column2 not in df.columns:
#     raise ValueError(f"列名 '{column1}' 或 '{column2}' 不存在于CSV文件中！")

# # 4. 创建交叉表（计算频数）
# heatmap_data = pd.crosstab(df[column1], df[column2])

# # 5. 绘制热力图
# plt.figure(figsize=(8, 6))
# sns.heatmap(heatmap_data, 
#             annot=True,   # 显示数值
#             fmt="d",      # 整数格式
#             cmap="YlGnBu", # 颜色方案
#             linewidths=.5, # 单元格边框线宽
#             cbar=True)    # 显示颜色条

# # 6. 添加标题和标签
# plt.title(f"热力图: {column1} vs {column2}")
# plt.xlabel(column2)
# plt.ylabel(column1)

# # 7. 保存图片（可选）
# output_path = "AIsleep\picture\\"+f"{column1}_vs_{column2}_hot.png"
# plt.savefig(output_path, dpi=300, bbox_inches="tight")
# print(f"热力图已保存至: {output_path}")

# # 8. 显示图形





'''
age bmi osa
'''
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression

# ============ Step 1: 读取数据 ============ #
df = pd.read_csv(r"AIsleep\data\merged_feature.csv")  # 修改为你的路径

# 强制转换标签为类别型（避免全是蓝色）
df["cfs-osa"] = df["cfs-osa"].astype("category")

X = df[["nsrr_age", "nsrr_bmi"]].values
y = df["cfs-osa"].astype(int).values   # 模型用 int

print("标签取值:", df["cfs-osa"].unique())
print("标签类型:", df["cfs-osa"].dtype)

# ============ Step 2: 训练逻辑回归分类器 ============ #
clf = LogisticRegression()
clf.fit(X, y)

# ============ Step 3: 生成网格点，用来画分割边界 ============ #
x_min, x_max = X[:, 0].min() - 2, X[:, 0].max() + 2
y_min, y_max = X[:, 1].min() - 2, X[:, 1].max() + 2

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 300),
    np.linspace(y_min, y_max, 300)
)
grid = np.c_[xx.ravel(), yy.ravel()]
Z = clf.predict_proba(grid)[:, 1].reshape(xx.shape)  # 概率输出

# ============ Step 4: 绘制散点图 + 分割曲线 ============ #
plt.figure(figsize=(8, 6))

# 按真实标签染色（现在一定会显示红蓝两种颜色）
sns.scatterplot(
    x="nsrr_age",
    y="nsrr_bmi",
    hue="cfs-osa",
    palette={0: "blue", 1: "red"},
    data=df,
    alpha=0.7
)

# 决策边界 (阈值0.5)
plt.contour(xx, yy, Z, levels=[0.5], linewidths=2, colors="green")

plt.title("OSA Age vs BMI with Decision Boundary", fontsize=14)
plt.xlabel("Age")
plt.ylabel("BMI")

# 修正 legend
plt.legend(title="OSA", labels=["Negative", "Positive"])

plt.grid(alpha=0.3)
plt.savefig("scatter_age_bmi_boundary.png", dpi=300, bbox_inches="tight")
plt.close()

# ============ Step 5: 计算分割两侧分布 ============ #
df["side"] = clf.predict(X)
counts = df.groupby(["side", "cfs-osa"]).size().unstack(fill_value=0)
print("分割之后两侧分布：")
print(counts)
