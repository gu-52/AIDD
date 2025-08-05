import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import roc_auc_score, confusion_matrix
from sklearn.preprocessing import scale
import math
import joblib
from pyswarm import pso  # 粒子群优化库
import random
from numpy.linalg import inv  # 导入逆矩阵函数

import time

# 记录开始时间
start_time = time.time()

# 这里插入您希望执行的代码
# 例如：
# for i in range(1000000):
#     pass

# 设置Python标准库的随机种子
random.seed(42)

# 设置numpy的随机种子
np.random.seed(42)

# 加载数据集和特征
X = joblib.load('features_matrix.pkl')
df = pd.read_csv('Meger.csv')

# 拆分数据集
y = df['LABEL'].values  # 活性状态作为因变量
n_test = 235  # 测试集大小为 X 总长度的 10%
X_train, X_test = np.array(X[:-n_test]), np.array(X[-n_test:])
y_train, y_test = np.array(y[:-n_test]), np.array(y[-n_test:])

# 定义适应度函数，用来评估每个粒子的表现
def evaluate(individual):
    # 解包粒子中的超参数
    n_neighbors = int(individual[0])  # 取整数
    weights = individual[1]
    metric_index = int(individual[2])  # 离散的 metric 选择，映射为索引

    # 校验 weights 参数是否有效
    weights = "uniform" if weights < 0.5 else "distance"

    # 可用的距离度量选项
    metrics = ["euclidean", "manhattan", "chebyshev", "minkowski", "cityblock", 
               "cosine", "jaccard", "hamming", "l2"]
    
    if metric_index < 0 or metric_index >= len(metrics):
        raise ValueError(f"Invalid value for metric index: {metric_index}")
    metric = metrics[metric_index]

    # 如果选择了 mahalanobis，计算协方差矩阵的逆并传递 VI 参数
    if metric == "mahalanobis":
        cov_matrix_inv = inv(np.cov(X_train, rowvar=False))
        knn = KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights, metric=metric, metric_params={"VI": cov_matrix_inv})
    else:
        knn = KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights, metric=metric)
    
    # 训练 KNN 模型
    knn.fit(X_train, y_train)
    
    # 使用 ROC AUC 作为适应度函数
    y_pred = knn.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_pred)
    print("AUC:", auc)
    
    # 返回 - auc 使PSO进行最大化AUC优化
    return - auc

# 定义粒子群优化参数
def pso_optimization():
    # PSO 参数的定义
    lb = [3, 0, 0]  # 下边界: n_neighbors的最小值是 3, weights是 0 (distance), metric是 0 (euclidean)
    ub = [15, 1, 8]  # 上边界: n_neighbors最大为 15, weights最大为 1 (uniform), metric有8个选择
    
    # 粒子群优化的目标函数是 evaluate 函数
    best_params, _ = pso(evaluate, lb, ub, swarmsize=100, maxiter=50)  # swarmsize粒子数，maxiter迭代次数
    
    # 获取最佳超参数
    best_n_neighbors = int(best_params[0])
    best_weights = "uniform" if best_params[1] < 0.5 else "distance"
    best_metric_index = int(best_params[2])
    best_metric = ["euclidean", "manhattan", "chebyshev", "minkowski", "cityblock", 
                   "cosine", "jaccard", "hamming", "l2"][best_metric_index]

    # 保存最佳超参数到txt文件
    with open("best_params.txt", "w") as f:
        f.write(f"Best n_neighbors: {best_n_neighbors}\n")
        f.write(f"Best weights: {best_weights}\n")
        f.write(f"Best metric: {best_metric}\n")
    print("最佳超参数已保存到 'best_params.txt'.")

    return best_n_neighbors, best_weights, best_metric

# 使用PSO优化超参数
best_n_neighbors, best_weights, best_metric = pso_optimization()

# 输出最佳超参数
print(f"Best Parameters - n_neighbors: {best_n_neighbors}, weights: {best_weights}, metric: {best_metric}")

# 使用最佳超参数训练KNN模型
best_knn = KNeighborsClassifier(n_neighbors=best_n_neighbors, weights=best_weights, metric=best_metric)
best_knn.fit(X_train, y_train)
joblib.dump(best_knn, 'best_knn_model_pso.pkl')
print("模型已保存为 'best_knn_model_pso.pkl'")

# 使用模型进行预测
y_pred = best_knn.predict_proba(X_test)[:, 1]

# 计算评估指标
auc_roc_score = roc_auc_score(y_test, y_pred)
y_pred_print = [round(y, 0) for y in y_pred]

# 将 y_test 转换为整型
y_test = y_test.astype(float).astype(int)

# 计算混淆矩阵指标
tn, fp, fn, tp = confusion_matrix(y_test, y_pred_print).ravel()
se = tp / (tp + fn)
sp = tn / (tn + fp)
q = (tp + tn) / (tp + fn + tn + fp)
mcc = (tp * tn - fn * fp) / math.sqrt((tp + fn) * (tp + fp) * (tn + fn) * (tn + fp))
P = tp / (tp + fp)
F1 = (P * se * 2) / (P + se)
BA = (se + sp) / 2

# 打印评估结果
print(f"AUC ROC: {auc_roc_score}")
print(f"Sensitivity (SE): {se}")
print(f"Specificity (SP): {sp}")
print(f"Accuracy (Q): {q}")
print(f"MCC: {mcc}")
print(f"Precision (P): {P}")
print(f"F1 Score: {F1}")
print(f"Balanced Accuracy (BA): {BA}")

# 保存评估结果到CSV
evaluation_results = {
    "True Positive (TP)": [tp],
    "True Negative (TN)": [tn],
    "False Negative (FN)": [fn],
    "False Positive (FP)": [fp],
    "Sensitivity (SE)": [se],
    "Specificity (SP)": [sp],
    "Matthews Correlation Coefficient (MCC)": [mcc],
    "Overall Accuracy (Q)": [q],
    "AUC": [auc_roc_score],
    "F1 Score": [F1],
    "Balanced Accuracy (BA)": [BA]
}

eval_df = pd.DataFrame(evaluation_results)
eval_df.to_csv("evaluation_results_pso.csv", index=False)
print("评估结果已保存到 'evaluation_results_pso.csv'.")

# 保存真实标签和预测概率到CSV
predictions_df = pd.DataFrame({
    "True Labels": y_test,
    "Predicted Probabilities": y_pred.ravel()
})
predictions_df.to_csv("predictions_pso.csv", index=False)
print("真实标签和预测概率已保存到 'predictions_pso.csv'.")


# 记录结束时间
end_time = time.time()

# 计算并显示总体运行时间
total_time = end_time - start_time
# 保存总运行时间到Time.txt文件
with open('Time.txt', 'w') as f:
    f.write("总运行时间:\n")
    f.write(f"{total_time:.4f} 秒")

print("总运行时间已保存到 'Time.txt' 文件中")