import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 读取数据
df = pd.read_csv(r"AIsleep\data\merged_feature.csv")

# 确保字段名一致
# cfs_sex: 性别 (0=女, 1=男)
# cfs-osa: 是否OSA (0=健康, 1=OSA)
# nsrr_age: 年龄
# cfs_bmi: BMI（假设字段名是这个，检查一下你的csv里是不是叫这个）

# ================= 散点密度图 ================= #
plt.figure(figsize=(14,6))

# 年龄 vs OSA
plt.subplot(1,2,1)
sns.kdeplot(
    data=df,
    x="nsrr_age", y="cfs-osa",
    hue="cfs_sex", fill=True, alpha=0.5, thresh=0.05
)
plt.title("Age vs OSA (colored by Sex)")
plt.xlabel("Age")
plt.ylabel("OSA (0=Healthy, 1=OSA)")

# BMI vs OSA
plt.subplot(1,2,2)
sns.kdeplot(
    data=df,
    x="nsrr_bmi", y="cfs-osa",
    hue="cfs_sex", fill=True, alpha=0.5, thresh=0.05
)
plt.title("BMI vs OSA (colored by Sex)")
plt.xlabel("BMI")
plt.ylabel("OSA (0=Healthy, 1=OSA)")

plt.tight_layout()
plt.savefig(r"AIsleep\picture\scatter_density_age_bmi.png", dpi=300)
plt.show()
