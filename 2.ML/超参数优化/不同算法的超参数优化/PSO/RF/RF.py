# -*- coding: utf-8 -*-
"""
Created on Wed Oct 16 16:53:11 2024

@author: rongge
"""

################################### descriptors + RF 模型构建 ############################################
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, confusion_matrix
import math
import joblib
from pyswarm import pso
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

# 拆分数据集
y = df['LABEL'].values  # 活性状态作为因变量
n_test = 235  # 测试集大小为 X 总长度的 10%
X_train, X_test = np.array(X[:-n_test]), np.array(X[-n_test:])
y_train, y_test = np.array(y[:-n_test]), np.array(y[-n_test:])

# 定义适应度函数
def evaluate(params):
    n_estimators, max_depth, min_samples_split, min_samples_leaf, max_features = params
    max_depth = None if max_depth == 0 else int(max_depth)  # 修正 max_depth 为 0 的情况

    # 确保 max_depth 是一个合法的整数，或者是 None
    if max_depth is not None and max_depth < 1:
        max_depth = None  # 如果 max_depth 为负数或零，将其设置为 None
    
    # 创建随机森林模型
    rf = RandomForestClassifier(
        n_estimators=int(n_estimators),
        max_depth=max_depth,
        min_samples_split=int(min_samples_split),
        min_samples_leaf=int(min_samples_leaf),
        max_features=['sqrt', 'log2', None][int(max_features)],
        random_state=0
    )
    
    # 训练模型
    rf.fit(X_train, y_train)
    
    # 预测
    y_pred = rf.predict_proba(X_test)[:, 1]
    
    # 计算 AUC 作为评估指标
    auc = roc_auc_score(y_test, y_pred)
    print("AUC:", auc)
    
    return -auc  # PSO优化是最小化目标，所以返回负AUC

# PSO参数设置
lb = [10, 0, 2, 1, 0]  # 下界
ub = [500, 20, 25, 12, 2]  # 上界

# 使用PSO进行超参数优化
best_params, best_auc = pso(evaluate, lb, ub, swarmsize=100, maxiter=50)

# 将最佳超参数转换为字典
best_params_dict = {
    "n_estimators": int(best_params[0]),
    "max_depth": None if best_params[1] == 0 else int(best_params[1]),
    "min_samples_split": int(best_params[2]),
    "min_samples_leaf": int(best_params[3]),
    "max_features": ['sqrt', 'log2', None][int(best_params[4])]
}

print("最佳参数:", best_params_dict)

# 使用最佳参数训练 Random Forest 模型并保存
best_rf = RandomForestClassifier(
    n_estimators=best_params_dict["n_estimators"],
    max_depth=best_params_dict["max_depth"],
    min_samples_split=best_params_dict["min_samples_split"],
    min_samples_leaf=best_params_dict["min_samples_leaf"],
    max_features=best_params_dict["max_features"],
    random_state=0
)
best_rf.fit(X_train, y_train)

# 保存训练好的模型
joblib.dump(best_rf, 'best_rf_model_pso.pkl')
print("模型已保存为 'best_rf_model_pso.pkl'")

# 使用模型进行预测
y_pred = best_rf.predict_proba(X_test)[:, 1]

# 计算评估指标
auc_roc_score = roc_auc_score(y_test, y_pred)
y_pred_print = [round(y, 0) for y in y_pred]
y_test = y_test.astype(float).astype(int)  # 将 y_test 转换为整型

# 计算混淆矩阵指标
tn, fp, fn, tp = confusion_matrix(y_test, y_pred_print).ravel()
se = tp / (tp + fn) if (tp + fn) > 0 else 0  # 灵敏度
sp = tn / (tn + fp) if (tn + fp) > 0 else 0  # 专一性
q = (tp + tn) / (tp + fn + tn + fp) if (tp + fn + tn + fp) > 0 else 0  # 整体预测准确率
mcc = (tp * tn - fn * fp) / math.sqrt((tp + fn) * (tp + fp) * (tn + fn) * (tn + fp)) if (tp + fn) * (tp + fp) * (tn + fn) * (tn + fp) > 0 else 0  # 马修斯相关系数
P = tp / (tp + fp) if (tp + fp) > 0 else 0  # 精确率
F1 = (2 * P * se) / (P + se) if (P + se) > 0 else 0  # F1分数
BA = (se + sp) / 2  # 平衡准确率

# 输出评估结果
print("真阳性tp:", tp, "真阴性tn:", tn, "假阴性fn:", fn, "假阳性fp:", fp)
print("灵敏度se:", se, "专一性sp:", sp, "马修斯相关系数mcc:", mcc)
print("整体预测准确率q:", q, "AUC:", auc_roc_score, "F1:", F1, "平衡准确率BA:", BA)

# 将最佳超参数保存到.txt文件
with open('best_hyperparameters_pso.txt', 'w') as f:
    f.write("最佳超参数设置:\n")
    for param, value in best_params_dict.items():
        f.write(f"{param}: {value}\n")

print("最佳超参数设置已保存到 'best_hyperparameters_pso.txt' 文件中")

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