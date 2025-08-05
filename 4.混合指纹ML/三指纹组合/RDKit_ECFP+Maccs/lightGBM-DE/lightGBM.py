import pandas as pd
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score, confusion_matrix
import joblib
from scipy.optimize import differential_evolution
import datetime
import math
import multiprocessing

import time

# 记录开始时间
start_time = time.time()

# 这里插入您希望执行的代码
# 例如：
# for i in range(1000000):
#     pass


# 设置随机种子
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
    
    # 解包参数
    n_estimators, learning_rate, num_leaves = params

    # 确保所有参数整数化并满足最小限制
    n_estimators = max(int(n_estimators), 1)
    learning_rate = max(learning_rate, 0.01)
    num_leaves = max(int(num_leaves), 2)

    # 创建并训练LGBM模型
    lgbm = LGBMClassifier(n_estimators=n_estimators, learning_rate=learning_rate, num_leaves=num_leaves)
    lgbm.fit(X_train, y_train)

    # 计算AUC作为适应度得分
    y_pred = lgbm.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_pred)

    print(f"Evaluating params: n_estimators={n_estimators}, learning_rate={learning_rate}, num_leaves={num_leaves}, AUC={auc}")

    return -auc  # 因为differential_evolution最小化目标函数

def print_progress(xk, convergence):
    print(f"Current Parameters: {xk}, Convergence: {convergence}")

# 定义参数范围
bounds = [
    (50, 150),        # n_estimators
    (0.01, 0.1),      # learning_rate
    (31, 70)          # num_leaves
]

# 使用差分进化算法优化，利用多核并行计算
result = differential_evolution(
    evaluate, 
    bounds, 
    strategy='best1bin', 
    maxiter=120, 
    popsize=100, 
    tol=0.01, 
    mutation=(0.5, 1.0), 
    recombination=0.7, 
    seed=42, 
    #workers=multiprocessing.cpu_count(),  # 使用所有可用核心
    workers=1,  # 使用所有可用核心
    callback=print_progress  # 添加这个行
)

# 获取最佳个体
best_params = result.x
best_params_dict = {
    "n_estimators": int(best_params[0]),
    "learning_rate": best_params[1],
    "num_leaves": int(best_params[2])
}

# 使用最佳参数训练模型并保存
best_lgbm = LGBMClassifier(**best_params_dict)
best_lgbm.fit(X_train, y_train)

timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
model_filename = f'best_lgbm_model_de_{timestamp}.pkl'
joblib.dump(best_lgbm, model_filename)
print(f"模型已保存为 '{model_filename}'")

y_pred = best_lgbm.predict_proba(X_test)[:, 1]

# 计算评估指标
auc_roc_score = roc_auc_score(y_test, y_pred)

# 将预测概率转换为类别标签
y_pred_print = [round(y, 0) for y in y_pred]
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

print("最佳参数:", best_params_dict)

# 存储最佳超参数
with open(f'best_hyperparameters_{timestamp}.txt', 'w') as f:
    f.write("最佳超参数设置:\n")
    for param, value in best_params_dict.items():
        f.write(f"{param}: {value}\n")

print(f"最佳超参数设置已保存到 'best_hyperparameters_{timestamp}.txt' 文件中")

# 输出性能指标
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


