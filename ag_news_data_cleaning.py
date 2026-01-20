from sklearn.datasets import fetch_20newsgroups
import pandas as pd


# 下载AG News数据集（subset='all'表示获取全部数据，remove去除无关内容）
news_data = fetch_20newsgroups(
    subset='all',
    remove=('headers', 'footers', 'quotes'),  # 去除冗余信息，简化数据
    shuffle=True,  # 打乱数据
    random_state=42  # 固定随机种子，保证结果可复现
)

# 将数据集转换为DataFrame（两列：文本内容、分类标签）
df = pd.DataFrame({
    'text': news_data.data,
    'label': news_data.target
})


# 1. 查看数据前5行
print("数据前5行：")
print(df.head())

# 2. 查看数据基本信息（是否有缺失值、数据类型）
print("\n数据基本信息：")
print(df.info())

# 3. 查看分类标签分布
print("\n分类标签分布：")
print(df['label'].value_counts())


# 1. 删除缺失值（如果有）
df = df.dropna()

# 2. 删除重复值
df = df.drop_duplicates(subset=['text'])  # 按文本内容去重

# 3. 筛选有效数据（去除空文本）
df = df[df['text'].str.strip() != '']  # 去除空白文本

# 4. 重置索引（去重后索引混乱，重置为连续索引）
df = df.reset_index(drop=True)


# 保存为CSV文件，方便后续使用（保存在当前文件夹下）
df.to_csv('cleaned_ag_news.csv', index=False, encoding='utf-8')
print("\n数据清洗完成！已保存为 cleaned_ag_news.csv")