import torch.nn as nn
import time
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
import pickle as pkl
from time import perf_counter
from sklearn.metrics import f1_score, roc_auc_score,accuracy_score
import torch
import torch.nn as nn
from torch.nn import Module
import torch.nn.functional as F
import math
import math
from scipy.sparse.csgraph import laplacian
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module
import scipy.sparse as sp
import networkx as nx
import sklearn.preprocessing as skpp
import pandas as pd

"""
Currently including AUCROC, Ranking based IF, IF, and GDIF.

More is being added...

"""
# 转换tensor到数值
def tensor_to_scalar(value):
    """将PyTorch tensor转换为Python标量数值"""
    if isinstance(value, torch.Tensor):
        return value.item() if value.numel() == 1 else value.tolist()
    return value

def accuracy(output, labels):
    output = output.squeeze()
    preds = (output > 0).type_as(labels)
    correct = preds.eq(labels).double()
    correct = correct.sum()
    return correct / len(labels)

def l2norm(matrix_1, matrix_2):
    """calculate Euclidean distance

    Args:
        matrix_1 (n*d np array): n is the number of instances, d is num of metric
        matrix_2 (n*d np array): same as matrix_1

    Returns:
        float: the row-wise Euclidean distance
    """
    return np.power(np.sum(np.power(matrix_1-matrix_2, 2), axis=1), 0.5)

def DTO(fairness_metric, performacne_metric, utopia_fairness=None, utopia_performance=None):
    """calculate DTO for each candidate multifpt

    Args:
        fairness_metric (List): fairness evaluation results (1-GAP)
        performacne_metric (List): performance evaluation results
    """

    fairness_metric, performacne_metric = np.array(fairness_metric), np.array(performacne_metric)
    # Best metric
    if (utopia_performance is None):
        utopia_performance = np.max(performacne_metric)
    if (utopia_fairness is None):
        utopia_fairness = np.max(fairness_metric)

    # Normalize
    performacne_metric = performacne_metric / utopia_performance
    fairness_metric = fairness_metric / utopia_fairness

    # Reshape and concatnate
    performacne_metric = performacne_metric.reshape(-1, 1)
    fairness_metric = fairness_metric.reshape(-1, 1)
    normalized_metric = np.concatenate([performacne_metric, fairness_metric], axis=1)

    # Calculate Euclidean distance
    return l2norm(normalized_metric, np.ones_like(normalized_metric))

def fair_metric_direct(pred, labels, sens):
    idx_s0 = sens == 0
    idx_s1 = sens == 1
    idx_s0_y1 = np.bitwise_and(idx_s0, labels == 1)
    idx_s1_y1 = np.bitwise_and(idx_s1, labels == 1)
    parity = abs(sum(pred[idx_s0]) / sum(idx_s0) - sum(pred[idx_s1]) / sum(idx_s1))
    equality = abs(
        sum(pred[idx_s0_y1]) / sum(idx_s0_y1)
        - sum(pred[idx_s1_y1]) / sum(idx_s1_y1)
    )
    return parity.item(), equality.item()


def fair_metric_2d(pred, labels, sens_A, sens_B):
    """
    计算二维交叉敏感属性的公平性指标

    参数:
    pred: 预测值数组
    labels: 真实标签数组
    sens_A: 第一个敏感属性数组
    sens_B: 第二个敏感属性数组

    返回:
    group_metrics: 各交叉组的PR和TPR
    dp_metrics: 交叉组之间的DP差异
    eo_metrics: 交叉组之间的EO差异
    """

    # 确保输入数组长度一致
    assert len(pred) == len(labels) == len(sens_A) == len(sens_B)

    # 如果输入是tensor，转换为numpy数组
    if isinstance(pred, torch.Tensor):
        pred = pred.cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()
    if isinstance(sens_A, torch.Tensor):
        sens_A = sens_A.cpu().numpy()
    if isinstance(sens_B, torch.Tensor):
        sens_B = sens_B.cpu().numpy()

    # 创建交叉组标识
    groups = {}
    groups['00'] = np.bitwise_and(sens_A == 0, sens_B == 0)
    groups['01'] = np.bitwise_and(sens_A == 0, sens_B == 1)
    groups['10'] = np.bitwise_and(sens_A == 1, sens_B == 0)
    groups['11'] = np.bitwise_and(sens_A == 1, sens_B == 1)

    # 计算各组的PR和TPR
    group_metrics = {}
    for group_name, idx in groups.items():
        n = np.sum(idx)
        if n == 0:
            group_metrics[group_name] = {'PR': 0.0, 'TPR': 0.0, 'size': 0}
            continue

        # 预测正值率 (PR)
        pr = np.sum(pred[idx]) / n
        pr = float(pr)  # 确保是Python浮点数

        # 真正率 (TPR) - 只有在有正样本时才计算
        idx_y1 = np.bitwise_and(idx, labels == 1)
        n_y1 = np.sum(idx_y1)
        if n_y1 == 0:
            tpr = 0.0
        else:
            tpr = np.sum(pred[idx_y1]) / n_y1
            tpr = float(tpr)  # 确保是Python浮点数

        group_metrics[group_name] = {'PR': pr, 'TPR': tpr, 'size': int(n)}

    # 计算交叉组之间的DP差异
    dp_pairs = [('00', '01'), ('00', '10'), ('00', '11'),
                ('01', '10'), ('01', '11'), ('10', '11')]

    dp_metrics = {}
    for pair in dp_pairs:
        g1, g2 = pair
        if group_metrics[g1]['size'] == 0 or group_metrics[g2]['size'] == 0:
            dp_metrics[f"{g1}-{g2}"] = 0.0
        else:
            dp_diff = abs(group_metrics[g1]['PR'] - group_metrics[g2]['PR'])
            dp_metrics[f"{g1}-{g2}"] = float(dp_diff)  # 确保是Python浮点数

    # 计算交叉组之间的EO差异
    eo_metrics = {}
    for pair in dp_pairs:
        g1, g2 = pair
        # 检查两个组是否都有正样本
        idx1_y1 = np.bitwise_and(groups[g1], labels == 1)
        idx2_y1 = np.bitwise_and(groups[g2], labels == 1)

        n1_y1 = np.sum(idx1_y1)
        n2_y1 = np.sum(idx2_y1)

        if n1_y1 == 0 or n2_y1 == 0:
            eo_metrics[f"{g1}-{g2}"] = 0.0
        else:
            tpr1 = np.sum(pred[idx1_y1]) / n1_y1
            tpr2 = np.sum(pred[idx2_y1]) / n2_y1
            eo_diff = abs(tpr1 - tpr2)
            eo_metrics[f"{g1}-{g2}"] = float(eo_diff)  # 确保是Python浮点数

    # 计算整体公平性指标
    dp_values = list(dp_metrics.values())
    eo_values = list(eo_metrics.values())

    overall_dp = np.mean(dp_values) if dp_values else 0.0
    overall_eo = np.mean(eo_values) if eo_values else 0.0

    # 计算最不公平的组对
    max_dp_pair = max(dp_metrics.items(), key=lambda x: x[1]) if dp_metrics else (None, 0.0)
    max_eo_pair = max(eo_metrics.items(), key=lambda x: x[1]) if eo_metrics else (None, 0.0)

    # 确保整体指标也是Python数值
    overall_dp = float(overall_dp)
    overall_eo = float(overall_eo)

    # 如果最不公平的组对存在，确保其值也是Python数值
    if max_dp_pair[0] is not None:
        max_dp_pair = (max_dp_pair[0], float(max_dp_pair[1]))
    if max_eo_pair[0] is not None:
        max_eo_pair = (max_eo_pair[0], float(max_eo_pair[1]))

    return {
        'group_metrics': group_metrics,
        'dp_differences': dp_metrics,
        'eo_differences': eo_metrics,
        'overall_dp': overall_dp,
        'overall_eo': overall_eo,
        'max_dp_pair': max_dp_pair,
        'max_eo_pair': max_eo_pair
    }


def compute_all_metrics(logits, labels, sens_list, idx_test=None, sens_pairs=None):
    """
    计算所有评估指标，包括准确性、公平性和交叉公平性指标

    参数:
    logits: 模型输出的logits
    labels: 真实标签
    sens_list: 敏感属性列表
    idx_test: 测试集索引 (可选)
    sens_pairs: 敏感属性对列表，用于交叉公平性评估 (可选)

    返回:
    包含所有评估指标的字典
    """
    # 如果提供了测试集索引，则应用索引
    if idx_test is not None:
        logits = logits[idx_test]
        labels = labels[idx_test]

    # 确保所有输入都是numpy数组
    if isinstance(logits, torch.Tensor):
        logits_np = logits.squeeze().cpu().numpy()
    else:
        logits_np = logits

    if isinstance(labels, torch.Tensor):
        labels_np = labels.cpu().numpy()
    else:
        labels_np = labels

    # 计算预测值
    preds = (logits_np > 0).astype(int)

    # 计算准确率
    acc = accuracy_score(labels_np, preds)
    acc = float(acc)

    # 计算AUC
    try:
        auc = roc_auc_score(labels_np, logits_np)
    except:
        auc = 0.0
    auc = float(auc)

    # 计算F1
    F1 = f1_score(labels_np, preds)
    F1 = float(F1)

    # 计算单属性公平性指标
    SP, EO = [], []
    DTO_DP_ACC, DTO_EO_ACC, DTO_DP_AUC, DTO_EO_AUC, DTO_DP_F1, DTO_EO_F1 = [], [], [], [], [], []
    u_f = 1
    u_p = 1

    # 准备敏感属性数组
    sens_list_np = []
    for s in sens_list:
        if isinstance(s, torch.Tensor):
            if idx_test is not None:
                sens_list_np.append(s[idx_test].cpu().numpy())
            else:
                sens_list_np.append(s.cpu().numpy())
        else:
            if idx_test is not None:
                sens_list_np.append(s[idx_test])
            else:
                sens_list_np.append(s)

    # 计算每个敏感属性的公平性指标
    for i, s in enumerate(sens_list_np):
        SP_t, EO_t = fair_metric_direct(preds, labels_np, s)

        # 确保公平性指标是Python数值类型
        SP_t = float(SP_t)
        EO_t = float(EO_t)

        SP.append(SP_t)
        EO.append(EO_t)

        # 计算DTO指标并确保是Python数值类型
        dto_dp_acc = DTO(1 - SP_t, acc, u_f, u_p)[0]
        dto_eo_acc = DTO(1 - EO_t, acc, u_f, u_p)[0]
        dto_dp_auc = DTO(1 - SP_t, auc, u_f, u_p)[0]
        dto_eo_auc = DTO(1 - EO_t, auc, u_f, u_p)[0]
        dto_dp_f1 = DTO(1 - SP_t, F1, u_f, u_p)[0]
        dto_eo_f1 = DTO(1 - EO_t, F1, u_f, u_p)[0]

        # 如果DTO返回的是tensor，转换为Python数值
        if hasattr(dto_dp_acc, 'item'):
            dto_dp_acc = dto_dp_acc.item()
        if hasattr(dto_eo_acc, 'item'):
            dto_eo_acc = dto_eo_acc.item()
        if hasattr(dto_dp_auc, 'item'):
            dto_dp_auc = dto_dp_auc.item()
        if hasattr(dto_eo_auc, 'item'):
            dto_eo_auc = dto_eo_auc.item()
        if hasattr(dto_dp_f1, 'item'):
            dto_dp_f1 = dto_dp_f1.item()
        if hasattr(dto_eo_f1, 'item'):
            dto_eo_f1 = dto_eo_f1.item()

        DTO_DP_ACC.append(dto_dp_acc)
        DTO_EO_ACC.append(dto_eo_acc)
        DTO_DP_AUC.append(dto_dp_auc)
        DTO_EO_AUC.append(dto_eo_auc)
        DTO_DP_F1.append(dto_dp_f1)
        DTO_EO_F1.append(dto_eo_f1)

    # 计算交叉公平性指标（如果提供了敏感属性对）
    cross_results = {}
    if sens_pairs is not None:
        cross_group_metrics = []
        cross_dp_metrics = []
        cross_eo_metrics = []
        cross_sens_pairs = []

        # 对每个敏感属性对进行评估
        for i, (a, b) in enumerate(sens_pairs):
            sens_A = sens_list_np[a]
            sens_B = sens_list_np[b]

            # 计算交叉公平性指标
            results = fair_metric_2d(preds, labels_np, sens_A, sens_B)

            # 记录敏感属性对的索引
            cross_sens_pairs.append((a, b))

            # 存储交叉组指标
            cross_group_metrics.append(results['group_metrics'])

            # 存储DP和EO差异
            cross_dp_metrics.append(results['dp_differences'])
            cross_eo_metrics.append(results['eo_differences'])

            # 打印每个敏感属性对的结果
            print(f"\n交叉敏感属性对 ({a}, {b}) 的公平性评估:")
            print("各交叉组的指标:")
            for group_id, metrics in results['group_metrics'].items():
                print(f"  组 {group_id}: PR={metrics['PR']:.4f}, TPR={metrics['TPR']:.4f}, "
                      f"样本数={metrics['size']}")

            print("交叉组之间的DP差异:")
            for pair, value in results['dp_differences'].items():
                print(f"  {pair}: {value:.4f}")

            print("交叉组之间的EO差异:")
            for pair, value in results['eo_differences'].items():
                print(f"  {pair}: {value:.4f}")

            print(f"整体DP差异: {results['overall_dp']:.4f}")
            print(f"整体EO差异: {results['overall_eo']:.4f}")
            print(f"最大DP差异对: {results['max_dp_pair'][0]} = {results['max_dp_pair'][1]:.4f}")
            print(f"最大EO差异对: {results['max_eo_pair'][0]} = {results['max_eo_pair'][1]:.4f}")

        cross_results = {
            'cross_sens_pairs': cross_sens_pairs,
            'cross_group_metrics': cross_group_metrics,
            'cross_dp_metrics': cross_dp_metrics,
            'cross_eo_metrics': cross_eo_metrics
        }

    # 返回所有指标
    return {
        'ACC': acc,
        'AUCROC': auc,
        'F1': F1,
        'SP': SP,
        'EO': EO,
        'DTO_DP_ACC': DTO_DP_ACC,
        'DTO_EO_ACC': DTO_EO_ACC,
        'DTO_DP_AUC': DTO_DP_AUC,
        'DTO_EO_AUC': DTO_EO_AUC,
        'DTO_DP_F1': DTO_DP_F1,
        'DTO_EO_F1': DTO_EO_F1,
        **cross_results  # 包含交叉公平性结果（如果有）
    }


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)

def jaccard_similarity(mat):
    """
    get jaccard similarity matrix
    :param mat: scipy.sparse.csc_matrix
    :return: similarity matrix of nodes
    """
    # make it a binary matrix
    mat_bin = mat.copy()
    mat_bin.data[:] = 1

    col_sum = mat_bin.getnnz(axis=0)
    ab = mat_bin.dot(mat_bin.T)
    aa = np.repeat(col_sum, ab.getnnz(axis=0))
    bb = col_sum[ab.indices]
    sim = ab.copy()
    sim.data /= (aa + bb - ab.data)
    return sim


def cosine_similarity(mat):
    """
    get cosine similarity matrix
    :param mat: scipy.sparse.csc_matrix
    :return: similarity matrix of nodes
    """
    mat_row_norm = skpp.normalize(mat, axis=1)
    sim = mat_row_norm.dot(mat_row_norm.T)
    return sim


def get_similarity_matrix(mat, metric=None):
    """
    get similarity matrix of nodes in specified metric
    :param mat: scipy.sparse matrix (csc, csr or coo)
    :param metric: similarity metric
    :return: similarity matrix of nodes
    """
    if metric == 'jaccard':
        return jaccard_similarity(mat.tocsc())
    elif metric == 'cosine':
        return cosine_similarity(mat.tocsc())
    else:
        raise ValueError('Please specify the type of similarity metric.')



def filter_similarity_matrix(sim, sigma):
    """
    filter value by threshold = mean(sim) + sigma * std(sim)
    :param sim: similarity matrix
    :param sigma: hyperparameter for filtering values
    :return: filtered similarity matrix
    """
    sim_mean = np.mean(sim.data)
    sim_std = np.std(sim.data)
    threshold = sim_mean + sigma * sim_std
    sim.data *= sim.data >= threshold  # filter values by threshold
    sim.eliminate_zeros()
    return sim


def symmetric_normalize(mat):
    """
    symmetrically normalize a matrix
    :param mat: scipy.sparse matrix (csc, csr or coo)
    :return: symmetrically normalized matrix
    """
    degrees = np.asarray(mat.sum(axis=0).flatten())
    degrees = np.divide(1, degrees, out=np.zeros_like(degrees), where=degrees != 0)
    degrees = np.diags(np.asarray(degrees)[0, :])
    degrees.data = np.sqrt(degrees.data)
    return degrees @ mat @ degrees



def calculate_group_lap(sim, sens):
    unique_sens = [int(x) for x in sens.unique(sorted=True).tolist()]
    num_unique_sens = sens.unique().shape[0]
    sens = [int(x) for x in sens.tolist()]
    m_list = [0]*num_unique_sens
    avgSimD_list = [[] for i in range(num_unique_sens)]
    sim_list = [sim.copy() for i in range(num_unique_sens)]

    for row, col in zip(*sim.nonzero()):
        sensRow = unique_sens[sens[row]]
        sensCol = unique_sens[sens[col]]
        if sensRow == sensCol:
            sim_list[sensRow][row,col] = 2*sim_list[sensRow][row,col]
            sim_to_zero_list = [x for x in unique_sens if x != sensRow]
            for sim_to_zero in sim_to_zero_list:
                sim_list[sim_to_zero][row,col] = 0
            m_list[sensRow] += 1
        else:
            m_list[sensRow] += 0.5
            m_list[sensRow] += 0.5

    lap = laplacian(sim)
    lap = lap.tocsr()
    for i in range(lap.shape[0]):
        sen_label = sens[i]
        avgSimD_list[sen_label].append(lap[i,i])
    avgSimD_list = [np.mean(l) for l in avgSimD_list]

    lap_list = [laplacian(sim) for sim in sim_list]

    return lap_list, m_list, avgSimD_list



def calculate_similarity_matrix(adj, features, metric=None, filterSigma = None, normalize = None, largestComponent=False):
    if metric in ['cosine', 'jaccard']:
        # build similarity matrix
        if largestComponent:
            graph = nx.from_scipy_sparse_matrix(adj)
            lcc = max(nx.connected_components(graph), key=len)  # take largest connected components
            adj = nx.to_scipy_sparse_matrix(graph, nodelist=lcc, dtype='float', format='csc')
        sim = get_similarity_matrix(adj, metric=metric)
        if filterSigma:
            sim = filter_similarity_matrix(sim, sigma=filterSigma)
        if normalize:
            sim = symmetric_normalize(sim)
    return sim



def convert_sparse_matrix_to_sparse_tensor(X):
    X = X.tocoo()

    X = torch.sparse_coo_tensor(torch.tensor([X.row.tolist(), X.col.tolist()]),
                              torch.tensor(X.data.astype(np.float32)))
    return X



def simi(output):  # new_version

    a = output.norm(dim=1)[:, None]
    the_ones = torch.ones_like(a)
    a = torch.where(a==0, the_ones, a)
    a_norm = output / a
    b_norm = output / a
    res = 5 * (torch.mm(a_norm, b_norm.transpose(0, 1)) + 1)

    return res

def avg_ndcg(x_corresponding, x_similarity, x_sorted_scores, y_ranks, top_k):

    c = 2 * torch.ones_like(x_sorted_scores[:, :top_k]).cuda()

    numerator = c.pow(x_sorted_scores[:, :top_k]) - 1
    denominator = torch.log2(2 + torch.arange(x_sorted_scores[:, :top_k].shape[1], dtype=torch.float)).repeat(x_sorted_scores.shape[0], 1).cuda()
    idcg = torch.sum((numerator / denominator), 1)
    new_score_rank = torch.zeros(y_ranks.shape[0], y_ranks[:, :top_k].shape[1])
    numerator = c.pow(x_corresponding.cuda()[:, :top_k]) - 1
    denominator = torch.log2(2 + torch.arange(new_score_rank[:, :top_k].shape[1], dtype=torch.float)).repeat(x_sorted_scores.shape[0], 1).cuda()
    ndcg_list = torch.sum((numerator / denominator), 1) / idcg
    avg_ndcg = torch.mean(ndcg_list)
    # print("Now Average NDCG@k = ", avg_ndcg.item())

    return avg_ndcg.item()


def lambdas_computation_only_review(x_similarity, y_similarity, top_k, k_para):
    max_num = 2000000
    x_similarity[range(x_similarity.shape[0]), range(x_similarity.shape[0])] = max_num * torch.ones_like(x_similarity[0, :])
    y_similarity[range(y_similarity.shape[0]), range(y_similarity.shape[0])] = max_num * torch.ones_like(y_similarity[0, :])

    # ***************************** ranking ******************************
    (x_sorted_scores, x_sorted_idxs) = x_similarity.sort(dim=1, descending=True)
    (y_sorted_scores, y_sorted_idxs) = y_similarity.sort(dim=1, descending=True)
    y_ranks = torch.zeros(y_similarity.shape[0], y_similarity.shape[0])
    the_row = torch.arange(y_similarity.shape[0]).view(y_similarity.shape[0], 1).repeat(1, y_similarity.shape[0])
    y_ranks[the_row, y_sorted_idxs] = 1 + torch.arange(y_similarity.shape[1]).repeat(y_similarity.shape[0], 1).float()
    length_of_k = k_para * top_k - 1
    y_sorted_idxs = y_sorted_idxs[:, 1 :(length_of_k + 1)]
    x_sorted_scores = x_sorted_scores[:, 1 :(length_of_k + 1)]
    x_corresponding = torch.zeros(x_similarity.shape[0], length_of_k)

    for i in range(x_corresponding.shape[0]):
        x_corresponding[i, :] = x_similarity[i, y_sorted_idxs[i, :]]

    return x_sorted_scores.cuda(), y_sorted_idxs.cuda(), x_corresponding.cuda()


def encode_onehot(labels):
    classes = set(labels)
    classes_dict = {c: np.identity(len(classes))[i, :] for i, c in
                    enumerate(classes)}
    labels_onehot = np.array(list(map(classes_dict.get, labels)),
                             dtype=np.int32)
    return labels_onehot



def auc_roc(y_hat, y, idx_test):
    print("****************************************")
    print("***************  AUCROC  ***************")

    print(y_hat)

    # output_preds = (y_hat.squeeze()>0).type_as(y).detach().cpu().numpy()
    output_preds = torch.zeros(y_hat.shape[0], 2)
    output_preds[y_hat[:, 1] > y_hat[:, 0], 1] = 1
    output_preds[y_hat[:, 1] <= y_hat[:, 0], 0] = 1
    output_preds = output_preds.cpu().numpy()

    print(y)
    print(output_preds)
    print(y.sum(axis=0))
    print(output_preds.sum(axis=0))

    # y = encode_onehot(y.cpu().numpy())
    auc_roc_value = roc_auc_score(y.cpu().numpy()[idx_test.cpu().numpy()], output_preds[idx_test.cpu().numpy()])
    print(auc_roc_value)
    y = 1 - y
    auc_roc_value = roc_auc_score(y.cpu().numpy()[idx_test.cpu().numpy()], output_preds[idx_test.cpu().numpy()])
    print(auc_roc_value)
    print("\n")

    return auc_roc_value



def ranking_based_IF(x, y_hat, idx_test, top_k):
    print("****************************************")
    print("**********  Ranking based IF  **********")

    y_similarity = simi(y_hat[idx_test])
    x_similarity = simi(x[idx_test])
    x_sorted_scores, y_sorted_idxs, x_corresponding = lambdas_computation_only_review(x_similarity, y_similarity, top_k, k_para=1)
    ndcg_value = avg_ndcg(x_corresponding, x_similarity, x_sorted_scores, y_sorted_idxs, top_k)
    print(ndcg_value)
    print("\n")

    return ndcg_value


def IF(adj, x, y_hat):
    print("****************************************")
    print("*****************  IF  *****************")

    row=adj._indices()[0].cpu().numpy()
    col=adj._indices ()[1].cpu().numpy()
    data=adj._values().cpu().numpy()
    shape=adj.size()


    adj=sp.csr_matrix((data,(row, col)), shape=shape)

    sim = calculate_similarity_matrix(adj, x, metric='cosine')
    lap = sparse_mx_to_torch_sparse_tensor(laplacian(sim)).cuda()

    individual_unfairness = torch.trace(torch.mm(y_hat.t(), torch.sparse.mm(lap, y_hat))).item()
        
    print(individual_unfairness)
    print("\n")

    return individual_unfairness

def GDIF(y_hat, sens):
    print("****************************************")
    print("***************  GDIF  *****************")

    lap_list, m_list, _ = calculate_group_lap(sim, sens)
    lap_list = [convert_sparse_matrix_to_sparse_tensor(X) for X in lap_list]
    lap_1 = lap_list[0].cuda()
    lap_2 = lap_list[1].cuda()
    m_u1 = m_list[0]
    m_u2 = m_list[1]

    f_u1 = torch.trace(torch.mm(y_hat.t(), torch.sparse.mm(lap_1, y_hat)))/m_u1
    f_u1 = f_u1.item()
    f_u2 = torch.trace(torch.mm(y_hat.t(), torch.sparse.mm(lap_2, y_hat)))/m_u2
    f_u2 = f_u2.item()

    GDIF_value = max(f_u1/f_u2, f_u2/f_u1)
    print(GDIF_value)
    print("\n")

    return GDIF_value



def individual_fairness_evaluation_cobo(adj, x, y_hat, y, sens, idx_test, top_k):

    print("****************************************")
    print("***************  AUCROC  ***************")

    print(y_hat)

    # output_preds = (y_hat.squeeze()>0).type_as(y).detach().cpu().numpy()
    output_preds = torch.zeros(y_hat.shape[0], 2)
    output_preds[y_hat[:, 1] > y_hat[:, 0], 1] = 1
    output_preds[y_hat[:, 1] <= y_hat[:, 0], 0] = 1
    output_preds = output_preds.cpu().numpy()

    print(y)
    print(output_preds)
    print(y.sum(axis=0))
    print(output_preds.sum(axis=0))

    # y = encode_onehot(y.cpu().numpy())
    auc_roc_value = roc_auc_score(y.cpu().numpy()[idx_test.cpu().numpy()], output_preds[idx_test.cpu().numpy()])
    print(auc_roc_value)
    y = 1 - y
    auc_roc_value = roc_auc_score(y.cpu().numpy()[idx_test.cpu().numpy()], output_preds[idx_test.cpu().numpy()])
    print(auc_roc_value)
    print("\n")



    # y = encode_onehot(y.cpu().numpy())
    # auc_roc_value = roc_auc_score(y[idx_test.cpu()], y_hat.detach().cpu().numpy()[idx_test.cpu()])
    # print(auc_roc_value)
    # y = 1 - y
    # auc_roc_value = roc_auc_score(y[idx_test.cpu()], y_hat.detach().cpu().numpy()[idx_test.cpu()])
    # print(auc_roc_value)
    # print("\n")


    print("****************************************")
    print("**********  Ranking based IF  **********")

    y_similarity = simi(y_hat[idx_test])
    x_similarity = simi(x[idx_test])
    x_sorted_scores, y_sorted_idxs, x_corresponding = lambdas_computation_only_review(x_similarity, y_similarity, top_k, k_para=1)
    ndcg_value = avg_ndcg(x_corresponding, x_similarity, x_sorted_scores, y_sorted_idxs, top_k)
    print(ndcg_value)
    print("\n")

    print("****************************************")
    print("*****************  IF  *****************")

    row=adj._indices()[0].cpu().numpy()
    col=adj._indices ()[1].cpu().numpy()
    data=adj._values().cpu().numpy()
    shape=adj.size()


    adj=sp.csr_matrix((data,(row, col)), shape=shape)

    sim = calculate_similarity_matrix(adj, x, metric='cosine')
    lap = sparse_mx_to_torch_sparse_tensor(laplacian(sim)).cuda()

    individual_unfairness = torch.trace(torch.mm(y_hat.t(), torch.sparse.mm(lap, y_hat))).item()
        
    print(individual_unfairness)
    print("\n")




    print("****************************************")
    print("***************  GDIF  *****************")

    lap_list, m_list, _ = calculate_group_lap(sim, sens)
    lap_list = [convert_sparse_matrix_to_sparse_tensor(X) for X in lap_list]
    lap_1 = lap_list[0].cuda()
    lap_2 = lap_list[1].cuda()
    m_u1 = m_list[0]
    m_u2 = m_list[1]

    f_u1 = torch.trace(torch.mm(y_hat.t(), torch.sparse.mm(lap_1, y_hat)))/m_u1
    f_u1 = f_u1.item()
    f_u2 = torch.trace(torch.mm(y_hat.t(), torch.sparse.mm(lap_2, y_hat)))/m_u2
    f_u2 = f_u2.item()

    GDIF = max(f_u1/f_u2, f_u2/f_u1)
    print(GDIF)
    print("\n")






























