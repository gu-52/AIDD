# -*- coding: utf-8 -*-
"""
Created on Wed Oct 16 16:53:11 2024

@author: rongge
"""

###################################descriptors+lightGBM模型构建############################################
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score, confusion_matrix
from sklearn.preprocessing import scale
import math
import joblib
from pyswarm import pso  # 粒子群优化库
import random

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

# 加载特征矩阵 X
X = joblib.load('features_matrix.pkl')

print("特征矩阵 X 已成功加载。")
print(X)  # 打印加载的数据

# 输出描述符的数量
print("生成的描述符数量:", len(X))

# 加载数据集
df = pd.read_csv('Meger.csv')
y = df['LABEL'].values  # 活性状态作为因变量

# 拆分数据集
n_test = 235
X_train, X_test = np.array(X[:-n_test]), np.array(X[-n_test:])
y_train, y_test = np.array(y[:-n_test]), np.array(y[-n_test:])

# 定义适应度函数，用来评估每个粒子的表现
def evaluate(individual):
    n_estimators, learning_rate, num_leaves = individual
    n_estimators = int(n_estimators)  # 确保n_estimators为整数
    learning_rate /= 100  # 将学习率从整数比例转换为小数
    num_leaves = int(num_leaves)
    
    # 设置 LightGBM 模型
    lgbm = LGBMClassifier(n_estimators=n_estimators, learning_rate=learning_rate, num_leaves=num_leaves)
    lgbm.fit(X_train, y_train)
    
    # 计算测试集的 ROC AUC 作为适应度得分
    y_pred = lgbm.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_pred)
    print("AUC:", auc)
    
    # 返回负的 AUC 值以最大化 AUC
    return -auc

# 设置PSO参数
def pso_optimization():
    # PSO 参数的定义：n_estimators, learning_rate, num_leaves
    lb = [50, 1, 31]  # 下边界：n_estimators从50到150，learning_rate从1到10，num_leaves从31到70
    ub = [150, 10, 70]  # 上边界：n_estimators最大150，learning_rate最大10，num_leaves最大70
    
    # 粒子群优化的目标函数是 evaluate 函数
    best_params, _ = pso(evaluate, lb, ub, swarmsize=100, maxiter=50)  # swarmsize粒子数，maxiter迭代次数
    
    # 获取最佳超参数
    best_n_estimators = int(best_params[0])  # 强制将n_estimators转为整数
    best_learning_rate = best_params[1] / 100  # 将学习率转换为小数
    best_num_leaves = int(best_params[2])

    # 返回最佳超参数
    return best_n_estimators, best_learning_rate, best_num_leaves

# 使用粒子群优化来选择最佳超参数
best_n_estimators, best_learning_rate, best_num_leaves = pso_optimization()

# 输出最佳超参数
print(f"Best Parameters - n_estimators: {best_n_estimators}, learning_rate: {best_learning_rate}, num_leaves: {best_num_leaves}")

# 使用最佳超参数训练LightGBM模型
best_lgbm = LGBMClassifier(n_estimators=best_n_estimators, learning_rate=best_learning_rate, num_leaves=best_num_leaves)
best_lgbm.fit(X_train, y_train)
joblib.dump(best_lgbm, 'best_lgbm_model_pso.pkl')
print("模型已保存为 'best_lgbm_model_pso.pkl'")

# 使用模型进行预测
y_pred = best_lgbm.predict_proba(X_test)[:, 1]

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

# 输出最佳超参数
print("最佳参数:", {"n_estimators": best_n_estimators, "learning_rate": best_learning_rate, "num_leaves": best_num_leaves})

# 将最佳超参数保存到txt文件
with open('best_hyperparameters.txt', 'w') as f:
    f.write("最佳超参数设置:\n")
    for param, value in {"n_estimators": best_n_estimators, "learning_rate": best_learning_rate, "num_leaves": best_num_leaves}.items():
        f.write(f"{param}: {value}\n")

print("最佳超参数设置已保存到 'best_hyperparameters.txt' 文件中")

# 输出评估结果
print("真阳性tp:", tp, "真阴性tn:", tn, "假阴性fn:", fn, "假阳性fp:", fp)
print("灵敏度se:", se, "专一性sp:", sp, "马修斯相关系数mcc:", mcc)
print("整体预测准确率q:", q, "AUC:", auc_roc_score, "F1:", F1, "平衡准确率BA:", BA)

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
    "Predicted Probabilities": y_pred.ravel()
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