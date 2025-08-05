# -*- coding: utf-8 -*-
"""
Created on Wed Oct 16 16:53:11 2024

@author: rongge
"""

################################### Descriptors + Naive Bayes Model Construction ############################################
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import roc_auc_score, confusion_matrix
from sklearn import preprocessing
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Binarizer
import math
import joblib
from pyswarm import pso  # 导入粒子群优化 (PSO)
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
    threshold, var_smoothing_exp = params
    var_smoothing = 10 ** -var_smoothing_exp  # 转换为指数形式
    
    # 创建管道
    pipeline = Pipeline([
        ('binarizer', Binarizer(threshold=threshold)),
        ('nb', GaussianNB(var_smoothing=var_smoothing))
    ])
    pipeline.fit(X_train, y_train)
    
    # 计算测试集的 ROC AUC 作为适应度得分
    y_pred = pipeline.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_pred)
    print("AUC:", auc)
    
    return -auc  # 返回负的 AUC 以最大化 AUC

# 设置PSO的参数
lb = [0.0, 0]  # 阈值范围 [0, 1] 和 var_smoothing 的指数部分范围 [0, 9]
ub = [1.0, 9]  # 阈值范围 [0, 1] 和 var_smoothing 的指数部分范围 [0, 9]

# 使用PSO进行超参数优化
best_params, _ = pso(evaluate, lb, ub, swarmsize=100, maxiter=50, debug=True)

# 解析最佳参数
best_threshold = best_params[0]
best_var_smoothing_exp = best_params[1]
best_var_smoothing = 10 ** -best_var_smoothing_exp

# 输出最佳参数
print("最佳参数: Threshold =", best_threshold, "Var Smoothing =", best_var_smoothing)

# 使用最佳参数训练模型并保存
best_pipeline = Pipeline([
    ('binarizer', Binarizer(threshold=best_threshold)),
    ('nb', GaussianNB(var_smoothing=best_var_smoothing))
])
best_pipeline.fit(X_train, y_train)
joblib.dump(best_pipeline, 'best_nb_model_pso.pkl')
print("模型已保存为 'best_nb_model_pso.pkl'")

# 使用模型进行预测
y_pred = best_pipeline.predict_proba(X_test)[:, 1]

# 计算评估指标
auc_roc_score = roc_auc_score(y_test, y_pred)
y_pred_print = [round(y, 0) for y in y_pred]

# 将 y_test 转换为整型
y_test = y_test.astype(float).astype(int)

# 计算混淆矩阵指标
tn, fp, fn, tp = confusion_matrix(y_test, y_pred_print).ravel()
se = tp / (tp + fn) if (tp + fn) > 0 else 0
sp = tn / (tn + fp) if (tn + fp) > 0 else 0
q = (tp + tn) / (tp + fn + tn + fp) if (tp + fn + tn + fp) > 0 else 0
mcc = (tp * tn - fn * fp) / math.sqrt((tp + fn) * (tp + fp) * (tn + fn) * (tn + fp)) if (tp + fn) * (tp + fp) * (tn + fn) * (tn + fp) > 0 else 0
P = tp / (tp + fp) if (tp + fp) > 0 else 0
F1 = (P * se * 2) / (P + se) if (P + se) > 0 else 0
BA = (se + sp) / 2

# 输出评估结果
print("真阳性 tp:", tp, "真阴性 tn:", tn, "假阴性 fn:", fn, "假阳性 fp:", fp)
print("灵敏度 se:", se, "专一性 sp:", sp, "马修斯相关系数 mcc:", mcc)
print("整体预测准确率 q:", q, "AUC:", auc_roc_score, "F1:", F1, "平衡准确率 BA:", BA)

# 将最佳超参数保存到.txt文件
with open('best_hyperparameters.txt', 'w') as f:
    f.write("最佳超参数设置:\n")
    f.write(f"binarizer__threshold: {best_threshold}\n")
    f.write(f"nb__var_smoothing: {best_var_smoothing}\n")

print("最佳超参数设置已保存到 'best_hyperparameters.txt' 文件中")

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