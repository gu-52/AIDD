#!/usr/bin/env python
# coding: utf-8

#GAT:


import deepchem as dc
from deepchem.models import GATModel
import numpy as np
import math
from sklearn.metrics import roc_auc_score, confusion_matrix, roc_curve, recall_score
import sys
import csv
import os
import time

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

transformers = []

# # 数据拆分
# splitter = dc.splits.RandomStratifiedSplitter()
# train_dataset, valid_dataset, test_dataset = splitter.train_valid_test_split(dataset=dataset,
#                                                                              frac_train=0.8,
#                                                                              frac_valid=0.1,
#                                                                              frac_test=0.1,
#                                                                              seed=1231)
train_dataset.X.shape

#GAT模型构建函数:
def model_builder(model_dir, **model_params):
    model = GATModel(mode='classification',n_tasks=len(tasks),**model_params)
    return model

#使用 ROC AUC（接收器操作特征曲线下面积）来进行模型性能的调参。
metric = dc.metrics.Metric(dc.metrics.roc_auc_score) #AUC来调参

#超参数字典:这是一个字典，指定了待调的超参数，包括 dropout 率和 alpha 值。
params_dict = {
    'weight_decay': [0, 10e-8, 10e-6, 10e-4],  # 权值衰减的大小
    'learning_rate': [0.01, 0.001, 0.0001],  # 学习速率
    'n_attention_heads': [8, 16, 32],  # 每个图注意力神经网络层中多头注意力的个数
    'dropout': [0, 0.1, 0.3, 0.5],  # 每层神经网络中使用的 dropout
    'alpha': [0.2, 0.1]  # alpha参数用于GAT的LeakyReLU激活函数
}


#超参数优化器:
optimizer=dc.hyper.GridHyperparamOpt(model_builder)

#超参数搜索:返回最佳模型、最佳超参数和所有结果
best, best_hyperparams,all_results= optimizer.hyperparam_search(params_dict,
                                                                  train_dataset,
                                                        
                                                                valid_dataset,
                                                                  metric)
# 输出最佳参数及其对应的评估指标
print("Best Hyperparameters:", best_hyperparams)

# 将最佳超参数保存到.txt文件
with open('best_hyperparameters.txt', 'w') as f:
    f.write("最佳超参数设置:\n")
    for param, value in best_hyperparams.items():
        f.write(f"{param}: {value}\n")

print("最佳超参数设置已保存到 'best_hyperparameters.txt' 文件中")

model = GATModel(mode='classification',
                 n_tasks=len(tasks),
                 dropout=best_hyperparams['dropout'],
                alpha = best_hyperparams['alpha'],
                batch_size = 32,
             learning_rate = 0.001)

num_epochs = 20     #修改
best_roc_auc_score = 0
valid_true = valid_dataset.y

tp1, tn1, fn1, fp1, se1, sp1, mcc1, q1, auc_roc_score1, F1_1, BA1 = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
tp2, tn2, fn2, fp2, se2, sp2, mcc2, q2, auc_roc_score2, F1_2, BA2 = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
tp3, tn3, fn3, fp3, se3, sp3, mcc3, q3, auc_roc_score3, F1_3, BA3 = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)


def score(dataset):
    y_true = []
    for x, y, w, id in dataset.itersamples():
        y_true.append(y)
    y_pred = model.predict(dataset)
    y_pre = y_pred[:, 1]
    auc_roc_score = roc_auc_score(np.array(y_true).squeeze(), y_pre)
    y_pred_print = np.argmax(y_pred, axis=-1)
    tn, fp, fn, tp = confusion_matrix(np.array(y_true).squeeze(), y_pred_print.squeeze()).ravel()
    se = tp / (tp + fn)
    sp = tn / (tn + fp)  # 也是R
    q = (tp + tn) / (tp + fn + tn + fp)
    mcc = (tp * tn - fn * fp) / math.sqrt((tp + fn) * (tp + fp) * (tn + fn) * (tn + fp))
    P = tp / (tp + fp)
    F1 = (P * se * 2) / (P + se)
    BA = (se + sp) / 2
    return tp, tn, fn, fp, se, sp, mcc, q, auc_roc_score, F1, BA


for i in range(num_epochs):
    loss = model.fit(train_dataset)
    y_pred = model.predict(valid_dataset)
    y_pre = y_pred[:, 1]
    auc_roc_score_test = roc_auc_score(np.array(valid_true).squeeze(), y_pre)
    # print(auc_roc_score_test)
    if auc_roc_score_test > best_roc_auc_score:
        best_roc_auc_score = auc_roc_score_test
        tp, tn, fn, fp, se, sp, mcc, q, auc_roc_score, F1, BA = score(train_dataset)
        tp1, tn1, fn1, fp1, se1, sp1, mcc1, q1, auc_roc_score1, F1_1, BA1 = tp, tn, fn, fp, se, sp, mcc, q, auc_roc_score, F1, BA
        tp, tn, fn, fp, se, sp, mcc, q, auc_roc_score, F1, BA = score(valid_dataset)
        tp2, tn2, fn2, fp2, se2, sp2, mcc2, q2, auc_roc_score2, F1_2, BA2 = tp, tn, fn, fp, se, sp, mcc, q, auc_roc_score, F1, BA
        tp, tn, fn, fp, se, sp, mcc, q, auc_roc_score, F1, BA = score(test_dataset)
        tp3, tn3, fn3, fp3, se3, sp3, mcc3, q3, auc_roc_score3, F1_3, BA3 = tp, tn, fn, fp, se, sp, mcc, q, auc_roc_score, F1, BA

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






