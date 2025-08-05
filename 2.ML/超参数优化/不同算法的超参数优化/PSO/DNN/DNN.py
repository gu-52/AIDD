# -*- coding: utf-8 -*-
"""
Created on Wed Oct 16 16:53:11 2024

@author: rongge
"""

import deepchem as dc
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
import math
import random
from pyswarm import pso
import joblib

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

# 提取标签列
y = df['LABEL'].values

# 拆分数据集为训练集和测试集
n_test = 235
X_train, X_test = np.array(X[:-n_test]), np.array(X[-n_test:])
y_train, y_test = np.array(y[:-n_test]), np.array(y[-n_test:])

# 数据标准化
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 包装数据集
train_dataset = dc.data.NumpyDataset(X_train, y_train)
valid_dataset = dc.data.NumpyDataset(X_test, y_test)
test_dataset = dc.data.NumpyDataset(X_test, y_test)

# 定义适应度函数
def evaluate(individual):
    layer_sizes = [int(round(size)) for size in individual[:3]]
    dropout = max(0.1, min(individual[3], 0.9))  # 确保 dropout 在 (0, 1) 之间

    print("Evaluating individual with layer sizes:", layer_sizes, "and dropout:", dropout)

    try:
        model = dc.models.MultitaskClassifier(
            n_tasks=1,
            n_features=X_train.shape[1],
            layer_sizes=layer_sizes,
            dropouts=[dropout] * len(layer_sizes)
        )
        model.fit(train_dataset, nb_epoch=5)
        y_pred_proba = model.predict(valid_dataset)

        if len(y_pred_proba.shape) == 3:
            y_pred_proba = y_pred_proba[:, 0, 1]
        elif len(y_pred_proba.shape) == 2 and y_pred_proba.shape[1] > 1:
            y_pred_proba = y_pred_proba[:, 1]

        auc_score = roc_auc_score(y_test, y_pred_proba)
        print("AUC:", auc_score)
        # 返回- auc来进行最大化优化
        return - auc_score
    except Exception as e:
        print(f"An error occurred during model evaluation: {e}")
        return 1.0  # 设置为1来确保这个点不会成为最优解

# 设置粒子群优化的参数
def pso_optimization():
    # PSO参数的定义
    lb = [32, 32, 32, 0.1]  # 每个维度的下边界
    ub = [256, 256, 256, 0.9]  # 每个维度的上边界

    # 粒子群优化的目标函数是evaluate函数
    best_params, _ = pso(evaluate, lb, ub, swarmsize=100, maxiter=50)

    # best_params 是一个包含 4 个元素的数组
    best_layer_sizes = [int(round(size)) for size in best_params[:3]]
    best_dropout = best_params[3]

    return best_layer_sizes, best_dropout

# 使用PSO优化超参数
best_layer_sizes, best_dropout = pso_optimization()

# 使用最佳超参数训练最终模型
model = dc.models.MultitaskClassifier(
    n_tasks=1,
    n_features=X_train.shape[1],
    layer_sizes=best_layer_sizes,
    dropouts=[best_dropout] * len(best_layer_sizes)
)

model.fit(train_dataset, nb_epoch=100)  # 使用更多的训练轮次
y_pred_proba = model.predict(test_dataset)

if len(y_pred_proba.shape) == 3:
    y_pred_proba = y_pred_proba[:, 0, 1]
elif len(y_pred_proba.shape) == 2 and y_pred_proba.shape[1] > 1:
    y_pred_proba = y_pred_proba[:, 1]

# 评估模型
auc_roc_score = roc_auc_score(y_test, y_pred_proba)
y_pred_print = [round(y) for y in y_pred_proba]
y_test = y_test.astype(float).astype(int)

tn, fp, fn, tp = confusion_matrix(y_test, y_pred_print).ravel()
se = tp / (tp + fn)
sp = tn / (tn + fp)
q = (tp + tn) / (tp + fn + tn + fp)
mcc = (tp * tn - fn * fp) / math.sqrt((tp + fn) * (tp + fp) * (tn + fn) * (tn + fp))
P = tp / (tp + fp)
F1 = (P * se * 2) / (P + se)
BA = (se + sp) / 2

# 输出评估结果
print("真阳性tp:", tp, "真阴性tn:", tn, "假阴性fn:", fn, "假阳性fp:", fp)
print("灵敏度se:", se, "专一性sp:", sp, "马修斯相关系数mcc:", mcc)
print("整体预测准确率q:", q, "AUC:", auc_roc_score, "F1:", F1, "平衡准确率BA:", BA)

# 输出结果
print(f"最佳超参数设置: Layer sizes: {best_layer_sizes}, Dropout: {best_dropout}")

# 保存最佳超参数设置到.txt文件
with open("best_hyperparameters.txt", "w") as f:
    f.write(f"最佳超参数设置: Layer sizes: {best_layer_sizes}, Dropout: {best_dropout}\n")

# 保存模型到文件
import torch

# 假设模型是基于 PyTorch 的
torch.save(model.model.state_dict(), 'my_pytorch_model.pth')
print("PyTorch 模型已保存到 'my_pytorch_model.pth'.")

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
eval_df.to_csv("evaluation_results.csv", index=False)
print("评估结果已保存到 'evaluation_results.csv'.")

# 保存真实标签和预测概率到CSV
predictions_df = pd.DataFrame({
    "True Labels": y_test,
    "Predicted Probabilities": y_pred_proba.ravel()
})
predictions_df.to_csv("predictions.csv", index=False)
print("真实标签和预测概率已保存到 'predictions.csv'.")

# 记录结束时间
end_time = time.time()

# 计算并显示总体运行时间
total_time = end_time - start_time
# 保存总运行时间到Time.txt文件
with open('Time.txt', 'w') as f:
    f.write("总运行时间:\n")
    f.write(f"{total_time:.4f} 秒")

print("总运行时间已保存到 'Time.txt' 文件中")
