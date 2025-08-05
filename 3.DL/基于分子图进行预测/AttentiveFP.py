#!/usr/bin/env python
# coding: utf-8

from deepchem.models import AttentiveFPModel
import sys
import deepchem as dc
import numpy as np
from sklearn.metrics import confusion_matrix
import math
from sklearn.metrics import roc_auc_score
from deepchem.feat.base_classes import MolecularFeaturizer
import os
import csv


np.seterr(divide='ignore', invalid='ignore')

# 导入文件
file = r'E:\code\code\code\PC9\course-drug\new-drug\AIDD\Day5\Data\MDA-MB-468.csv'
tasks = ['Label']


# 实例特征化方法
featurizer = dc.feat.MolGraphConvFeaturizer(use_edges=True)

# 实例化数据读取器
loader = dc.data.CSVLoader(tasks=tasks,
                           feature_field="Smiles",
                           featurizer=featurizer)
dataset = loader.create_dataset(file, shard_size=8192)
transformers = []


# 数据拆分
splitter = dc.splits.RandomStratifiedSplitter()
train_dataset, valid_dataset, test_dataset = splitter.train_valid_test_split(dataset=dataset,
                                                                             frac_train=0.8,
                                                                             frac_valid=0.1,
                                                                             frac_test=0.1,
                                                                             seed=1231)

## 划分训练集和测试集
#n_test = 235  # 测试集大小为 10%
#X_train, X_test = X[:-n_test], X[-n_test:]
#y_train, y_test = y[:-n_test], y[-n_test:]

train_dataset.X.shape
#(1271)

model = AttentiveFPModel(mode='classification',
                             n_tasks=len(tasks),
                             batch_size=32)

# Fit trained model
num_epochs = 100  #修改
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


for i in range(num_epochs):     #nb_epoch=1 修改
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


# 修改后的 csvwt_lis 代码
csvwt_lis = [
    "AttentiveFP",
    "{}".format(os.path.basename(file)[:-4]),
    q1, F1_1,  # 删除 BA1
    se1, sp1, mcc1, tn1, fp1, fn1, tp1, auc_roc_score1, "",
    q3, F1_3,  # 删除 BA3
    se3, sp3, mcc3, tn3, fp3, fn3, tp3, auc_roc_score3, "",
    q2, F1_2,  # 删除 BA2
    se2, sp2, mcc2, tn2, fp2, fn2, tp2, auc_roc_score2
]

with open('AttentiveFP_result_{}.csv'.format(os.path.basename(file)[:-4]), 'a', encoding="utf-8", newline="") as file:
    file_writer = csv.writer(file)
    file_writer.writerow(csvwt_lis)


