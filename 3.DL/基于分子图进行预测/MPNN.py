#DNN网络

# In[3]:


import sys
import deepchem as dc
import numpy as np
from sklearn.metrics import confusion_matrix
import math
from sklearn.metrics import roc_auc_score
from deepchem.feat.base_classes import MolecularFeaturizer
from deepchem.models.torch_models import MPNNModel

np.seterr(divide='ignore', invalid='ignore')

# 导入文件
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

#############################################MPNN模型##############################################
def model_builder(model_dir,**model_params):
    model = MPNNModel(mode='classification',
                  n_tasks=len(tasks),
                  batch_size=32, **model_params)
    return model

#以优化AUC为目的进行调优
metric = dc.metrics.Metric(dc.metrics.roc_auc_score) 

##########################超参数优化
params_dict = {
    'weight_decay': [10e-8, 10e-6, 10e-4],  # 权值衰减大小
    'learning_rate': [0.01, 0.001, 0.0001],  # 学习速率
    'graph_conv_layers': [[64, 64], [128, 128], [256, 256]],  # 图卷积层的通道宽度大小
    'num_layer_set2set': [2, 3, 4],  # set2set 层的数量
    'node_out_feats': [16, 32, 64],  # 最终节点的表示向量的长度
    'edge_hidden_feats': [16, 32, 64]  # 隐藏边的表示向量的长度
}


#网格搜索进行超参数优化
optimizer = dc.hyper.GridHyperparamOpt(model_builder)

#找出最优参数
best,best_params,all_results=optimizer.hyperparam_search(params_dict,
                                                                  train_dataset,
                                                                  valid_dataset,
                                                                  metric)
# 模型选择（超参）  使用找到的最佳超参数构建最终的分类模型
model = MPNNModel(mode='classification',
                  n_tasks=len(tasks),
                  batch_size=32,
                  **best_params)

# Fit trained model
# Fit trained model 
#初始化参数：设定训练的轮数 num_epochs，初始化最佳 AUC 分数和一些统计变量（如真阳性、真阴性等）
num_epochs = 20           #修改
best_roc_auc_score = 0
valid_true = []
tp1, tn1, fn1, fp1, se1, sp1, mcc1, q1, auc_roc_score1, F1_1 = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
tp2, tn2, fn2, fp2, se2, sp2, mcc2, q2, auc_roc_score2, F1_2 = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
tp3, tn3, fn3, fp3, se3, sp3, mcc3, q3, auc_roc_score3, F1_3 = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
for x, y, w, id in valid_dataset.itersamples():
    valid_true.append(y)


def score(dataset):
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


for i in range(num_epochs):         #nb_epoch=1修改
    loss = model.fit(train_dataset, nb_epoch=1)
    # print("Epoch %d loss: %f" % (i, loss))
    y_pred = model.predict(valid_dataset)
    y_pre = y_pred[:, 1].squeeze()
    auc_roc_score_test = roc_auc_score(valid_true, y_pre)
    if auc_roc_score_test > best_roc_auc_score:
        best_roc_auc_score = auc_roc_score_test

        tp, tn, fn, fp, se, sp, mcc, q, auc_roc_score, F1 = score(train_dataset)
        tp1, tn1, fn1, fp1, se1, sp1, mcc1, q1, auc_roc_score1, F1_1 = tp, tn, fn, fp, se, sp, mcc, q, auc_roc_score, F1
        tp, tn, fn, fp, se, sp, mcc, q, auc_roc_score, F1 = score(valid_dataset)
        tp2, tn2, fn2, fp2, se2, sp2, mcc2, q2, auc_roc_score2, F1_2 = tp, tn, fn, fp, se, sp, mcc, q, auc_roc_score, F1
        tp, tn, fn, fp, se, sp, mcc, q, auc_roc_score, F1 = score(test_dataset)
        tp3, tn3, fn3, fp3, se3, sp3, mcc3, q3, auc_roc_score3, F1_3 = tp, tn, fn, fp, se, sp, mcc, q, auc_roc_score, F1

# 输出最佳参数及其对应的评估指标
print("Best Hyperparameters:", best_params)

# 将最佳超参数保存到.txt文件
with open('best_hyperparameters.txt', 'w') as f:
    f.write("最佳超参数设置:\n")
    for param, value in best_params.items():
        f.write(f"{param}: {value}\n")

print("最佳超参数设置已保存到 'best_hyperparameters.txt' 文件中")



#输出结果：打印训练、验证和测试集的统计信息，包括 TP、TN、FN、FP、敏感性、特异性等。
print('train_score:')
print('TP:', tp1, 'FN:', fn1, 'TN:', tn1, 'FP:', fp1)
print('SE:', se1, 'SP:', sp1)
print('MCC:', mcc1, 'Q:', q1)
print('auc_roc:', auc_roc_score1)
print('F1:', F1_1)

print('valid_score:')
print('TP:', tp2, 'FN:', fn2, 'TN:', tn2, 'FP:', fp2)
print('SE:', se2, 'SP:', sp2)
print('MCC:', mcc2, 'Q:', q2)
print('auc_roc:', auc_roc_score2)
print('F1:', F1_2)

print('test_score:')
print('TP:', tp3, 'FN:', fn3, 'TN:', tn3, 'FP:', fp3)
print('SE:', se3, 'SP:', sp3)
print('MCC:', mcc3, 'Q:', q3)
print('auc_roc:', auc_roc_score3)
print('F1:', F1_3)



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

