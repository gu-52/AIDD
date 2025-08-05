#!/usr/bin/env python
# coding: utf-8

import time
import os
import csv
import numpy as np
import pandas as pd
import deepchem as dc
from deepchem.models import AttentiveFPModel
from sklearn.metrics import confusion_matrix, roc_auc_score
import math
import random
from deepchem.hyper import GridHyperparamOpt

# 记录开始时间
start_time = time.time()

# 设置随机种子
random.seed(42)
np.random.seed(42)

# 导入文件
file = r'E:\code\code\code\PC9\course-drug\new-drug\AIDD\Gu\code\3.DL\1.基于分子图进行预测\Data\MDA-MB-468.csv'
tasks = ['Label']

# 实例特征化方法
featurizer = dc.feat.MolGraphConvFeaturizer(use_edges=True)

# 实例化数据读取器
loader = dc.data.CSVLoader(tasks=tasks,
                           feature_field="Smiles",
                           featurizer=featurizer)
dataset = loader.create_dataset(file, shard_size=8192)
transformers = []

# 获取数据的总数量
n_samples = len(dataset)

# 计算各部分的数据索引
test_indices = np.arange(n_samples - 235, n_samples)  # 倒数 1-235 的数据作为 test_dataset
valid_indices = np.arange(n_samples - 470, n_samples - 235)  # 倒数 235-470 的数据作为 valid_dataset
train_indices = np.arange(0, n_samples - 470)  # 其余的数据作为 train_dataset

# 创建新的数据集，使用相应的索引进行拆分
train_dataset = dc.data.NumpyDataset(dataset.X[train_indices], dataset.y[train_indices])
valid_dataset = dc.data.NumpyDataset(dataset.X[valid_indices], dataset.y[valid_indices])
test_dataset = dc.data.NumpyDataset(dataset.X[test_indices], dataset.y[test_indices])

# 网格搜索参数定义
param_grid = {
    'dropout': [0, 0.1, 0.5],
    'graph_feat_size': [50, 100, 200],
    'num_timesteps': [1, 2, 3],
    'num_layers': [2, 3, 4],
    'learning_rate': [0.01, 0.001, 0.0001],
    'weight_decay': [0, 10e-4, 10e-2]
}

# 定义score计算函数
def score(dataset, model):
    y_true = []
    for x, y, w, id in dataset.itersamples():
        y_true.append(y)
    y_pred = model.predict(dataset)
    y_pre = y_pred[:, 1].squeeze()
    auc_roc_score = roc_auc_score(y_true, y_pre)
    y_pred_print = np.argmax(y_pred, axis=-1)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_print.squeeze()).ravel()
    se = tp / (tp + fn)
    sp = tn / (tn + fp)
    q = (tp + tn) / (tp + fn + tn + fp)
    mcc = (tp * tn - fn * fp) / math.sqrt((tp + fn) * (tp + fp) * (tn + fn) * (tn + fp))
    P = tp / (tp + fp)
    F1 = (P * sp * 2) / (P + sp)
    return tp, tn, fn, fp, se, sp, mcc, q, auc_roc_score, F1


# 定义模型创建函数
# 修改 create_model 函数以接收 model_dir 参数
def create_model(dropout, graph_feat_size, num_timesteps, num_layers, learning_rate, weight_decay, model_dir=None):
    model = AttentiveFPModel(
        mode='classification',
        n_tasks=len(tasks),
        batch_size=32,
        dropout=dropout,
        graph_feat_size=graph_feat_size,
        num_timesteps=num_timesteps,
        num_layers=num_layers,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        model_dir=model_dir  # 添加 model_dir 参数
    )
    return model


# 定义目标函数
def objective_function(params):
    model = create_model(params)
    num_epochs = 20  # 修改
    best_roc_auc_score = 0
    valid_true = []

    # 获取训练集标签
    for x, y, w, id in valid_dataset.itersamples():
        valid_true.append(y)

    for i in range(num_epochs):
        loss = model.fit(train_dataset, nb_epoch=1)
        y_pred = model.predict(valid_dataset)
        y_pre = y_pred[:, 1].squeeze()
        auc_roc_score_test = roc_auc_score(valid_true, y_pre)
        if auc_roc_score_test > best_roc_auc_score:
            best_roc_auc_score = auc_roc_score_test

    return best_roc_auc_score

# 使用GridHyperparamOpt进行超参数优化
optimizer = GridHyperparamOpt(model_builder=create_model)  # 传递模型构建函数

# 使用optimizer.hyperparam_search方法来进行超参数搜索
from deepchem.metrics import roc_auc_score

# 使用 GridHyperparamOpt 进行超参数优化时，传递指标函数
best_params, best_score = optimizer.hyperparam_search(
    param_grid, 
    train_dataset, 
    valid_dataset, 
    metric=dc.metrics.Metric(roc_auc_score)
)



# 输出最佳参数及其对应的评估指标
print("Best Hyperparameters:", best_params)
print("Best AUC-ROC score:", best_score)

# 将最佳超参数保存到.txt文件
with open('best_hyperparameters.txt', 'w') as f:
    f.write("最佳超参数设置:\n")
    for param, value in best_params.items():
        f.write(f"{param}: {value}\n")

print("最佳超参数设置已保存到 'best_hyperparameters.txt' 文件中")

# 训练模型并评估最终性能
model = create_model(best_params)
model.fit(train_dataset, nb_epoch=20)

# 获取最终的评估指标
tp, tn, fn, fp, se, sp, mcc, q, auc_roc_score, F1 = score(train_dataset, model)
tp1, tn1, fn1, fp1, se1, sp1, mcc1, q1, auc_roc_score1, F1_1 = tp, tn, fn, fp, se, sp, mcc, q, auc_roc_score, F1
tp, tn, fn, fp, se, sp, mcc, q, auc_roc_score, F1 = score(valid_dataset, model)
tp2, tn2, fn2, fp2, se2, sp2, mcc2, q2, auc_roc_score2, F1_2 = tp, tn, fn, fp, se, sp, mcc, q, auc_roc_score, F1
tp, tn, fn, fp, se, sp, mcc, q, auc_roc_score, F1 = score(test_dataset, model)
tp3, tn3, fn3, fp3, se3, sp3, mcc3, q3, auc_roc_score3, F1_3 = tp, tn, fn, fp, se, sp, mcc, q, auc_roc_score, F1

# 写入评估结果到CSV文件
# 写入评估结果到CSV文件
evaluation_results = {
    "True Positive (TP)": [tp3],
    "True Negative (TN)": [tn3],
    "False Negative (FN)": [fn3],
    "False Positive (FP)": [fp3],
    "Sensitivity (SE)": [se3],
    "Specificity (SP)": [sp3],
    "Matthews Correlation Coefficient (MCC)": [mcc3],
    "Overall Accuracy (Q)": [q3],
    "AUC": [auc_roc_score3],
    "F1 Score": [F1_3],
    "Balanced Accuracy (BA)": [(se3 + sp3) / 2]
}

eval_df = pd.DataFrame(evaluation_results)
eval_df.to_csv("evaluation_results.csv", index=False)
print("评估结果已保存到 'evaluation_results.csv'.")

# 保存真实标签和预测概率到CSV
predictions_df = pd.DataFrame({
    "True Labels": test_dataset.y.flatten(),
    "Predicted Probabilities": model.predict(test_dataset)[:, 1].squeeze()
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

# 写入模型结果到CSV
csvwt_lis = [
    "AttentiveFP",
    "{}".format(os.path.basename(file)[:-4]),
    best_score,  # AUC最优得分
    best_params['dropout'], best_params['graph_feat_size'], best_params['num_timesteps'], best_params['num_layers'],
    best_params['learning_rate'], best_params['weight_decay'],
    auc_roc_score, F1,
    se, sp, mcc, q
]

with open(f'AttentiveFP_result_{os.path.basename(file)[:-4]}.csv', 'a', encoding="utf-8", newline="") as file:
    file_writer = csv.writer(file)
    file_writer.writerow(csvwt_lis)

print("模型结果已保存到 'AttentiveFP_result.csv'")