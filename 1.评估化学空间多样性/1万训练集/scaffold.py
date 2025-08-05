
#####################################化学空间多样性分析############################
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import Descriptors
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
import collections
from scipy.cluster.hierarchy import linkage, fcluster


# 读取 CSV 文件
df = pd.read_csv('Meger.csv')

# 检查数据类型和缺失值
print(df.info())
print(df.head())

# 第一列是 SMILES，第二列是标签
# 过滤掉空值
df = df.dropna(subset=[df.columns[0], df.columns[1]])

# 将 SMILES 字符串转换为分子对象
mols = [Chem.MolFromSmiles(smi) for smi in df.iloc[:, 0].astype(str)]
labels = df.iloc[:, 1].astype(str).tolist()

# 过滤掉无效的分子
mols = [mol for mol in mols if mol is not None]
labels = [labels[i] for i, mol in enumerate(mols) if mol is not None]

# 计算分子描述符
def get_molecular_descriptors(mols):
    descriptors = []
    for mol in mols:
        descriptor_values = [
            Descriptors.MolWt(mol),  # 分子量
            Descriptors.MolLogP(mol),  # LogP
        ]
        descriptors.append(descriptor_values)
    return np.array(descriptors)

# 计算分子描述符
X = get_molecular_descriptors(mols)

# 标准化数据
X = StandardScaler().fit_transform(X)

# 使用 K-最近邻计算 K-距离
k = 5  # 选择 K 值
neighbors = NearestNeighbors(n_neighbors=k)
neighbors_fit = neighbors.fit(X)
distances, indices = neighbors_fit.kneighbors(X)

# 取第 K 个邻居的距离并排序
k_distance = np.sort(distances[:, k - 1], axis=0)

# 绘制 K-距离图
plt.figure(figsize=(10, 6))
plt.plot(k_distance)
plt.title(f'K-Distance Graph (K={k})')
plt.xlabel('Data Points sorted by distance')
plt.ylabel(f'Distance to {k}-th Nearest Neighbor')
plt.grid()
plt.show()

# 选择一个合适的阈值来定义簇（可以根据 K-距离图的肘部手动调整）
# 使用层次聚类
# 计算距离矩阵并进行层次聚类
Z = linkage(X, method='ward')  # 使用 Ward 方法进行聚类

# 选择一个合适的阈值来定义簇
threshold = 0.01  # 根据您的数据选择合适的阈值
labels_scluster = fcluster(Z, threshold, criterion='distance')

# 计算每个簇的大小
cluster_sizes = collections.Counter(labels_scluster)

# 计算骨架多样性的百分比
num_clusters = len(set(labels_scluster)) - (1 if -1 in labels_scluster else 0)  # 不包括噪声点
total_molecules = len(mols)
diversity_percentage = (num_clusters / total_molecules) * 100

# 划分训练集和测试集
#X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.1, random_state=42)

# 假设 X 和 labels 是已准备好的特征和标签数据
n_test = 235  # 测试集大小为 X 总长度的 1%

# 将最后235组PTK2的数据作为测试集，前作为训练集
# 使用 numpy 切片进行分割
# 使用切片分割并转换为 numpy 数组
X_train, X_test = np.array(X[:-n_test]), np.array(X[-n_test:])
y_train, y_test = np.array(labels[:-n_test]), np.array(labels[-n_test:])

# 验证分割结果
print("训练集大小:", X_train.shape, y_train.shape)
print("测试集大小:", X_test.shape, y_test.shape)


# 计算分子量（MW）和 ALogP
molecular_weights = [Descriptors.MolWt(mol) for mol in mols]
ALogP_values = [Descriptors.MolLogP(mol) for mol in mols]

# 将分子量和 ALogP 转换为 NumPy 数组
MW = np.array(molecular_weights)
ALogP = np.array(ALogP_values)

# 打印 MW 和 ALogP 的数据
print(f'MW shape: {MW.shape}, ALogP shape: {ALogP.shape}')
print(f'MW data: {MW}')
print(f'ALogP data: {ALogP}')

# 计算并打印最大值和最小值
print(f'MW 最大值: {max(MW)}, 最小值: {min(MW)}')
print(f'ALogP 最大值: {max(ALogP)}, 最小值: {min(ALogP)}')

# 绘制散点图
plt.figure(figsize=(12, 6))

# 获取训练集和测试集的索引
train_non_inhibitor_indices = np.where(np.array(y_train) == '0')[0]
train_inhibitor_indices = np.where(np.array(y_train) == '1')[0]
test_non_inhibitor_indices = np.where(np.array(y_test) == '0')[0]
test_inhibitor_indices = np.where(np.array(y_test) == '1')[0]

import matplotlib.pyplot as plt

# 创建散点图
plt.scatter(MW[train_non_inhibitor_indices], 
            ALogP[train_non_inhibitor_indices], 
            color='blue', label='Non-Inhibitor (Train)', alpha=0.5)

plt.scatter(MW[train_inhibitor_indices], 
            ALogP[train_inhibitor_indices], 
            color='orange', label='Inhibitor (Train)', alpha=0.5)

plt.scatter(MW[test_non_inhibitor_indices], 
            ALogP[test_non_inhibitor_indices], 
            color='green', label='Non-Inhibitor (Test)', alpha=0.5)

plt.scatter(MW[test_inhibitor_indices], 
            ALogP[test_inhibitor_indices], 
            color='red', label='Inhibitor (Test)', alpha=0.5)

# 设置字体和大小
plt.xlabel('Molecular Weight (MW)', fontsize=14, fontname='Times New Roman')
plt.ylabel('ALogP', fontsize=14, fontname='Times New Roman')
plt.title('Molecular Weight vs ALogP', fontsize=16, fontname='Times New Roman')

# 将图例放在左上角
plt.legend(fontsize=12, frameon=True, loc='upper left', prop={'family': 'Times New Roman'})
plt.grid(False)

# 显示图形
plt.tight_layout()  # 自动调整布局以防止标签重叠
plt.show()



# 打印每个簇的大小
for cluster_id, size in cluster_sizes.items():
    print(f'Cluster {cluster_id}: {size} molecules')

# 打印骨架多样性的百分比
print(f'Total Molecules: {total_molecules}')
print(f'Number of Unique Clusters: {num_clusters}')
print(f'Scaffold Diversity Percentage: {diversity_percentage:.2f}%')





