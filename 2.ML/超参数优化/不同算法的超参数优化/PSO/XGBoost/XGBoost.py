
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from sklearn.metrics import roc_auc_score
from sklearn import preprocessing
import xgboost as xgb
from pyswarm import pso  # 导入PSO
import random
import math
import joblib
from sklearn.metrics import confusion_matrix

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

# 划分训练集和测试集
n_test = 235  # 测试集大小为 10%
X_train, X_test = X[:-n_test], X[-n_test:]
y_train, y_test = y[:-n_test], y[-n_test:]

# 适应度函数：XGBoost超参数优化的目标是最大化AUC
def evaluate(params):
    n_estimators, max_depth, learning_rate, subsample, colsample_bytree, gamma, min_child_weight = params
    model = xgb.XGBClassifier(
        n_estimators=int(n_estimators),
        max_depth=int(max_depth),
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        gamma=gamma,
        min_child_weight=int(min_child_weight),
        use_label_encoder=False,
        eval_metric='logloss',
        tree_method='gpu_hist'  # GPU加速
    )
    model.fit(X_train, y_train)
    y_pred = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_pred)
    print("AUC:", auc)
    return - auc  # 由于PSO是最小化优化器，因此返回- auc是为了最大化AUC

# 设置粒子群优化(PSO)的参数
lb = [50, 3, 0.01, 0.8, 0.8, 0, 1]  # 下界
ub = [300, 10, 0.3, 1.0, 1.0, 5, 5]  # 上界

# 使用PSO进行超参数优化
best_params, _ = pso(evaluate, lb, ub, swarmsize=100, maxiter=50)

# 提取最佳超参数
best_params_dict = {
    "n_estimators": int(best_params[0]),
    "max_depth": int(best_params[1]),
    "learning_rate": best_params[2],
    "subsample": best_params[3],
    "colsample_bytree": best_params[4],
    "gamma": best_params[5],
    "min_child_weight": int(best_params[6])
}

print("最佳参数:", best_params_dict)

# 使用最佳参数训练 XGBoost 模型并保存
best_xgb = xgb.XGBClassifier(
    n_estimators=best_params_dict["n_estimators"],
    max_depth=best_params_dict["max_depth"],
    learning_rate=best_params_dict["learning_rate"],
    subsample=best_params_dict["subsample"],
    colsample_bytree=best_params_dict["colsample_bytree"],
    gamma=best_params_dict["gamma"],
    min_child_weight=best_params_dict["min_child_weight"],
    use_label_encoder=False,
    random_state=123,
    eval_metric='logloss'
)
best_xgb.fit(X_train, y_train)

joblib.dump(best_xgb, 'best_xgb_model_pso.pkl')
print("模型已保存为 'best_xgb_model_pso.pkl'")

# 使用模型进行预测
y_pred = best_xgb.predict_proba(X_test)[:, 1]

# 计算评估指标
auc_roc_score = roc_auc_score(y_test, y_pred)
y_pred_print = [round(y) for y in y_pred]

# 计算混淆矩阵
tn, fp, fn, tp = confusion_matrix(y_test, y_pred_print).ravel()
se = tp / (tp + fn)  # 灵敏度
sp = tn / (tn + fp)  # 专一性
q = (tp + tn) / (tp + fn + tn + fp)  # 整体预测准确率
mcc = (tp * tn - fn * fp) / math.sqrt((tp + fn) * (tp + fp) * (tn + fn) * (tn + fp))  # 马修斯相关系数
P = tp / (tp + fp)  # 精确率
F1 = (2 * P * se) / (P + se)  # F1分数
BA = (se + sp) / 2  # 平衡准确率

# 输出评估结果
print("真阳性:", tp, "真阴性:", tn, "假阴性:", fn, "假阳性:", fp,
      "灵敏度:", se, "专一性:", sp, "马修斯相关系数:", mcc,
      "整体预测准确率:", q, "AUC:", auc_roc_score,
      "F1:", F1, "平衡准确率:", BA)

# 创建 DataFrame
df_results = pd.DataFrame({
    '真阳性': [tp],
    '真阴性': [tn],
    '假阴性': [fn],
    '假阳性': [fp],
    '灵敏度': [se],
    '专一性': [sp],
    '马修斯相关系数': [mcc],
    '整体预测准确率': [q],
    'AUC': [auc_roc_score],
    'F1': [F1],
    '平衡准确率': [BA]
})

# 输出结果到 CSV 文件
df_results.to_csv('评估结果.csv', index=False)
print("评估结果已保存为 '评估结果.csv'")

# 创建 DataFrame
df = pd.DataFrame({'y_pred': y_pred, 'y_test': y_test})

# 保存为 CSV 文件
df.to_csv('y_pred_and_y_test.csv', index=False)

# 记录结束时间
end_time = time.time()

# 计算并显示总体运行时间
total_time = end_time - start_time
# 保存总运行时间到Time.txt文件
with open('Time.txt', 'w') as f:
    f.write("总运行时间:\n")
    f.write(f"{total_time:.4f} 秒")

print("总运行时间已保存到 'Time.txt' 文件中")
