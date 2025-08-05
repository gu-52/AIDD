
import os
import deepchem as dc
from deepchem.models.graph_models import GraphConvModel
import deepchem as dc
from deepchem.models import GATModel
import numpy as np
import pandas as pd
import math
from sklearn.metrics import roc_auc_score, confusion_matrix, roc_curve, recall_score
import sys
import csv
import os
import tensorflow as tf

import tensorflow as tf
from tensorflow.keras import layers, models
import deepchem
import tensorflow as tf
import keras



print('DeepChem version:', deepchem.__version__)
print('TensorFlow version:', tf.__version__)
print('Keras version:', keras.__version__)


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
featurizer = dc.feat.ConvMolFeaturizer()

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


# 定义模型构建函数
def model_builder(model_dir, batch_normalize=True, **model_params):
    num_dense_layer = model_params.pop('num_dense_layer', 3)  # 默认三层
    model = GraphConvModel(
        len(tasks),
        model_dir=model_dir,
        batch_normalize=batch_normalize,
        num_dense_layer=num_dense_layer,  # 使用超参数搜索的结果
        **model_params
    )
    return model


# 定义评估指标
metric = dc.metrics.Metric(dc.metrics.roc_auc_score)

# 定义超参数搜索空间
params_dict = {
    'weight_decay': [0, 10e-8, 10e-6, 10e-4],  # 权值衰减的大小
    'graph_conv_layers': [[64, 64], [128, 128], [256, 256]],  # 图卷积层的通道宽度大小
    'learning_rate': [0.01, 0.001, 0.0001],  # 学习速率
    'dense_layer_size': [64, 128, 256],  # 全连接层的大小
    'batch_size': [32, 64, 128],  # 批大小
    'num_dense_layer': [1, 2, 3]  # 隐含层数量
}

# 实例化优化器
optimizer = dc.hyper.GridHyperparamOpt(model_builder)

# 执行超参数搜索
best, best_hyperparams, all_results = optimizer.hyperparam_search(
    params_dict,
    train_dataset,
    valid_dataset,
    metric,
    max_iter=20  # 限制最大迭代次数，避免训练时间过长        #待修改
)

# 保存最佳超参数到TXT文件
with open("best_hyperparameters.txt", "w") as f:
    f.write("Best Hyperparameters:\n")
    f.write(f"Batch Size: {best_hyperparams.get('batch_size', 'N/A')}\n")
    f.write(f"Learning Rate: {best_hyperparams.get('learning_rate', 'N/A')}\n")
    f.write(f"Dense Layer Size: {best_hyperparams.get('dense_layer_size', 'N/A')}\n")
    f.write(f"Number of Dense Layers: {best_hyperparams.get('num_dense_layer', 'N/A')}\n")


# 输出最优模型和超参数
print("Best Hyperparameters:", best_hyperparams)
print("All Results:", all_results)

# 使用最佳超参数构建最终模型
# 从字典中获取超参数值
batch_size = best_hyperparams['batch_size']
learning_rate = best_hyperparams['learning_rate']
dense_layer_size = best_hyperparams['dense_layer_size']

model = GraphConvModel(
    len(tasks),
    batch_size=batch_size,  # 使用解构后的变量
    mode='classification',
    learning_rate=learning_rate,  # 使用解构后的变量
    dense_layer_size=dense_layer_size,  # 使用解构后的变量
    num_dense_layer=3  # 设置隐含层为三层
)

num_dense_layer = best_hyperparams.get('num_dense_layer', 3)  # 默认值为3
model = GraphConvModel(
    len(tasks),
    batch_size=batch_size,                 # 使用解构后的变量
    mode='classification',
    learning_rate=learning_rate,          # 使用解构后的变量
    dense_layer_size=dense_layer_size,
    num_dense_layer=num_dense_layer  # 使用搜索结果中的隐含层数
)

# 训练模型
#初始化参数：设定训练的轮数 num_epochs，初始化最佳 AUC 分数和一些统计变量（如真阳性、真阴性等）
num_epochs = 20      #待修改
best_roc_auc_score = 0
valid_true = []
tp1, tn1, fn1, fp1, se1, sp1, mcc1, q1, auc_roc_score1, F1_1 = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
tp2, tn2, fn2, fp2, se2, sp2, mcc2, q2, auc_roc_score2, F1_2 = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
tp3, tn3, fn3, fp3, se3, sp3, mcc3, q3, auc_roc_score3, F1_3 = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0)

# 收集真实标签
valid_true = []
for x, y, w, id in valid_dataset.itersamples():
    valid_true.append(y)

# 定义评分函数
def score(dataset):
    y_true = []
    for x, y, w, id in dataset.itersamples():
        y_true.append(y)
    y_pred = model.predict(dataset)
    y_pre = y_pred[:, 0, 1]
    auc_roc_score = roc_auc_score(np.array(y_true).squeeze(), y_pre)
    y_pred_print = np.argmax(y_pred, axis=-1)
    tn, fp, fn, tp = confusion_matrix(np.array(y_true).squeeze(), y_pred_print.squeeze()).ravel()
    se = tp / (tp + fn)
    sp = tn / (tn + fp)
    q = (tp + tn) / (tp + fn + tn + fp)
    mcc = (tp * tn - fn * fp) / math.sqrt((tp + fn) * (tp + fp) * (tn + fn) * (tn + fp))
    P = tp / (tp + fp)
    F1 = (P * se * 2) / (P + se)
    BA = (se + sp) / 2
    return tp, tn, fn, fp, se, sp, mcc, q, auc_roc_score, F1, BA

# 训练模型并评估
best_roc_auc_score = 0                  
results = []
# 训练并保存每轮AUC值及预测
for epoch in range(num_epochs):
    loss = model.fit(train_dataset, nb_epoch=1)
    auc_roc = roc_auc_score(valid_true, model.predict(valid_dataset)[:, 0, 1])
    print(f"Epoch {epoch + 1}: Validation AUC = {auc_roc}")
    results.append({"epoch": epoch + 1, "validation_auc": auc_roc})

    # 收集测试集的真实值
    test_true = []
    for x, y, w, id in test_dataset.itersamples():
        test_true.append(y)

    # 保存测试集的预测概率与真实值
    y_pred_test = model.predict(test_dataset)[:, 0, 1]
    test_results = pd.DataFrame({"true": test_true, "predicted": y_pred_test})
    test_results.to_csv(f"epoch_{epoch + 1}_test_results.csv", index=False)

# #保存最终模型
# model.save()

# 计算并保存最终结果
tp_train, tn_train, fn_train, fp_train, se_train, sp_train, mcc_train, q_train, auc_train, F1_train, BA_train = score(train_dataset, model)
tp_val, tn_val, fn_val, fp_val, se_val, sp_val, mcc_val, q_val, auc_val, F1_val, BA_val = score(valid_dataset, model)
tp_test, tn_test, fn_test, fp_test, se_test, sp_test, mcc_test, q_test, auc_test, F1_test, BA_test = score(test_dataset, model)

# 保存结果到CSV
result_dict = {
    "Metric": ["TP", "TN", "FN", "FP", "SE", "SP", "MCC", "Q", "AUC", "F1", "BA"],
    "Train": [tp_train, tn_train, fn_train, fp_train, se_train, sp_train, mcc_train, q_train, auc_train, F1_train, BA_train],
    "Validation": [tp_val, tn_val, fn_val, fp_val, se_val, sp_val, mcc_val, q_val, auc_val, F1_val, BA_val],
    "Test": [tp_test, tn_test, fn_test, fp_test, se_test, sp_test, mcc_test, q_test, auc_test, F1_test, BA_test]
}

results_df = pd.DataFrame(result_dict)
results_df.to_csv("final_results.csv", index=False)

## 输出结果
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



