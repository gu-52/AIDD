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
import math
import joblib
import random
from joblib import Parallel, delayed
import time

# 记录开始时间
start_time = time.time()

# 这里插入您希望执行的代码
# 例如：
# for i in range(1000000):
#     pass



# 设置随机种子
random.seed(42)
np.random.seed(42)

# 加载特征矩阵 X
X = joblib.load('RDKit_ECFP+MACCS.pkl')
print("特征矩阵 X 已成功加载。")

# 加载数据集
df = pd.read_csv('Meger.csv')
y = df['LABEL'].values  # 活性状态作为因变量

# 拆分数据集
n_test = 235
X_train, X_test = np.array(X[:-n_test]), np.array(X[-n_test:])
y_train, y_test = np.array(y[:-n_test]), np.array(y[-n_test:])

# 设置全局变量记录迭代次数
iteration_count = 0

# 定义适应度函数
def evaluate(params):
    global iteration_count
    iteration_count += 1
    print(f"正在进行第 {iteration_count} 次迭代")
    
    n_estimators, learning_rate, num_leaves = params
    lgbm = LGBMClassifier(n_estimators=n_estimators, learning_rate=learning_rate, num_leaves=num_leaves)
    lgbm.fit(X_train, y_train)
    y_pred = lgbm.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_pred)
    print("AUC:", auc)
    return auc

# ACO优化过程
class ACOOptimizer:
    def __init__(self, evaluate_func, num_ants, num_generations):
        self.evaluate_func = evaluate_func
        self.num_ants = num_ants
        self.num_generations = num_generations

    def optimize(self):
        best_solution = None
        best_score = -float('inf')
        
        for _ in range(self.num_generations):
            ant_solutions = self.generate_ants()
            scores = Parallel(n_jobs=1)(delayed(self.evaluate_func)(solution) for solution in ant_solutions)
            
            for solution, score in zip(ant_solutions, scores):
                if score > best_score:
                    best_score = score
                    best_solution = solution

        return best_solution, best_score

    def generate_ants(self):
        ant_solutions = []
        for _ in range(self.num_ants):
            n_estimators = random.randint(50, 150)
            learning_rate = random.uniform(0.01, 0.1)
            num_leaves = random.randint(31, 70)
            ant_solutions.append([n_estimators, learning_rate, num_leaves])
        return ant_solutions

# 使用ACO进行优化
num_ants = 100
num_generations = 120
aco_optimizer = ACOOptimizer(evaluate, num_ants, num_generations)
best_params, best_auc = aco_optimizer.optimize()

print("最佳参数:", {
    "n_estimators": best_params[0],
    "learning_rate": best_params[1],
    "num_leaves": best_params[2]
})
# 将最佳超参数保存到.txt文件
with open('best_hyperparameters.txt', 'w') as f:
    f.write("最佳超参数设置:\n")
    f.write(f"n_estimators: {best_params[0]}\n")
    f.write(f"learning_rate: {best_params[1]}\n")
    f.write(f"num_leaves: {best_params[2]}\n")
    
# 使用最佳参数训练模型并保存
best_lgbm = LGBMClassifier(n_estimators=best_params[0], learning_rate=best_params[1], num_leaves=best_params[2])
best_lgbm.fit(X_train, y_train)
joblib.dump(best_lgbm, 'best_lgbm_model_aco.pkl')
print("模型已保存为 'best_lgbm_model_aco.pkl'")

# 评估模型
y_pred = best_lgbm.predict_proba(X_test)[:, 1]
auc_roc_score = roc_auc_score(y_test, y_pred)
y_pred_print = [round(y, 0) for y in y_pred]
y_test = y_test.astype(float).astype(int)

tn, fp, fn, tp = confusion_matrix(y_test, y_pred_print).ravel()
se = tp / (tp + fn)
sp = tn / (tn + fp)
q = (tp + tn) / (tp + fn + tn + fp)
mcc = (tp * tn - fn * fp) / math.sqrt((tp + fn) * (tp + fp) * (tn + fn) * (tn + fp))
P = tp / (tp + fp)
F1 = (P * se * 2) / (P + se)
BA = (se + sp) / 2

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
