import numpy as np
import torch
import torch.nn.functional as F
import math
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from scipy.sparse import coo_matrix
from tqdm import tqdm
import scipy.sparse as sp
from tqdm import tqdm
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import hamming
import random
from scipy.special import expit  # 用于sigmoid函数
import os



def sensitive_group_assignment(args, data):
    emb = data.x.to(args.device)
    sens = data.sens.to(args.device)
    train_list = data.train_mask.to(args.device)[:500]

    group0_indices = train_list[sens[train_list] == 0]
    group1_indices = train_list[sens[train_list] == 1]

    X_group0 = emb[group0_indices]
    X_group1 = emb[group1_indices]

    XtX_group0 = X_group0 @ X_group0.T
    XtX_group1 = X_group1 @ X_group1.T
    PROJ_group0 = args.gamma * X_group0.T @ torch.inverse(torch.eye(XtX_group0.size(0)).to(args.device) + XtX_group0) @ X_group0
    PROJ_group1 = args.gamma * X_group1.T @ torch.inverse(torch.eye(XtX_group1.size(0)).to(args.device) + XtX_group1) @ X_group1
    PROJ_group0 = emb @ PROJ_group0.T
    PROJ_group1 = emb @ PROJ_group1.T

    dist_group0 = torch.norm(emb - PROJ_group0, dim=1)
    dist_group1 = torch.norm(emb - PROJ_group1, dim=1)


    logits = torch.stack([-dist_group0, -dist_group1], dim=1)
    probabilities = torch.softmax(logits, dim=1)
    sens_pred = torch.argmax(probabilities, dim=1)
    return sens_pred


def fair_edge_mask(args, data):
    if isinstance(data.adj, torch.Tensor):
        # 如果是稠密张量，先转为 numpy 数组再转为 SciPy 稀疏矩阵
        if data.adj.is_sparse:
            # 处理 PyTorch 稀疏张量
            adj_np = data.adj.to_dense().cpu().numpy()  # 转为稠密 numpy 数组
        else:
            # 处理 PyTorch 稠密张量
            adj_np = data.adj.cpu().numpy()
        # 转为 SciPy 稀疏矩阵（根据密度选择合适格式，这里用 csr）
        adj = sp.csr_matrix(adj_np)
    else:
        # 已经是 SciPy 稀疏矩阵，直接使用
        adj = data.adj

        # 后续正常处理
    adj = adj.tocoo()  # 现在可以安全调用 tocoo() 了
    # adj = data.adj.tocoo()
    sens_pred = sensitive_group_assignment(args, data).cpu()
    row, col, data = adj.row, adj.col, adj.data

    sens_row = sens_pred[row]
    sens_col = sens_pred[col]

    probs = np.where(sens_row != sens_col,args.epsilon, 1 - args.epsilon)
    mask = np.random.rand(len(data)) < probs

    row_masked = row[mask]
    col_masked = col[mask]

    edge_index = torch.tensor([row_masked, col_masked], dtype=torch.long, device=args.device)
    return edge_index

# ==
def fixed_prompt(x, idx_train, sens_list, lambda_val=0.5, verbose=False):
    """
    优化版本的固定Prompt函数，适用于大规模图数据
    """
    return _distance_prompt(x, idx_train, sens_list, lambda_val, verbose)


def _distance_prompt(x, idx_train, sens_list, lambda_val, verbose):
    """优化后的distance prompt处理"""
    # 只处理训练样本
    train_idx = idx_train
    train_emb = x[train_idx]

    # 处理敏感属性
    full_sens = torch.stack(sens_list, dim=1)
    train_sens = full_sens[train_idx]

    if train_sens.dim() == 1:
        train_sens = train_sens.unsqueeze(1)

    num_train = len(train_idx)

    # 1. 使用更高效的汉明距离计算
    # 对于二值属性，汉明距离等于属性值不同的位置数量
    # 计算每个样本与其他所有样本的属性差异
    diff = train_sens.unsqueeze(1) != train_sens.unsqueeze(0)
    D_attr = diff.sum(dim=2).float()  # 在属性维度上求和

    # 将对角线设置为最小值，避免自匹配
    D_attr.fill_diagonal_(0)

    # 2. 批量查找最大距离样本
    # 找到每行最大值的索引（除了自己）
    max_distance_indices = torch.argmax(D_attr, dim=1)

    # 3. 批量混合特征
    aug_emb = x.clone()
    for i, idx in enumerate(tqdm(train_idx, desc="Mixup in Distance", disable=not verbose)):
        x_c = train_emb[max_distance_indices[i]]
        aug_emb[idx] = lambda_val * x[idx] + (1 - lambda_val) * x_c

    return aug_emb

# ===
def _multi_sens_nearest_neighbor_prompt(x,idx_train,  sens_list, lambda_val, k=5):
    """
    针对多二值敏感属性的最近邻反事实生成

    参数:
    X: 特征矩阵 (n_samples, n_features)
    sensitive_matrix: 多二值敏感属性矩阵 (n_samples, n_sensitive_attrs)
    k: 考虑的最近邻数量
    min_diff: 最小敏感属性差异要求

    返回:
    反事实特征矩阵
    """
    X = x[idx_train]
    # 确保X在CPU上，因为NearestNeighbors需要numpy数组
    X_np = X.cpu().numpy() if hasattr(X, 'is_cuda') and X.is_cuda else X

    # 处理敏感属性
    sensitive_full = torch.stack(sens_list, dim=1)
    sensitive_matrix = sensitive_full[idx_train]
    n_samples, n_sensitive = sensitive_matrix.shape

    # 创建与X相同设备和类型的零矩阵
    if hasattr(X, 'is_cuda') and X.is_cuda:
        counterfactuals = torch.zeros_like(X)
    else:
        counterfactuals = np.zeros_like(X_np)

    # 为每个样本找到k个最近邻（基于特征相似性）
    nbrs = NearestNeighbors(n_neighbors=k + 1, algorithm='ball_tree').fit(X_np)
    distances, indices = nbrs.kneighbors(X_np)

    for i in tqdm(range(n_samples), desc="Finding Nearest Neighbors"):
        current_sens = sensitive_matrix[i]

        # 在最近邻中寻找敏感属性差异足够大的样本
        candidate_indices = []
        candidate_diffs = []

        for j in range(1, k + 1):  # 跳过自身(索引0)
            neighbor_idx = indices[i, j]
            neighbor_sens = sensitive_matrix[neighbor_idx]

            # 计算敏感属性差异（汉明距离）
            sens_diff = hamming(current_sens.cpu().numpy(), neighbor_sens.cpu().numpy()) * n_sensitive

            # 只考虑差异足够大的样本
            if sens_diff >= int(n_sensitive / 2):
                candidate_indices.append(neighbor_idx)
                candidate_diffs.append(sens_diff)

        # 如果有符合条件的候选样本
        if candidate_indices:
            # 选择敏感属性差异最大的样本
            max_diff_idx = np.argmax(candidate_diffs)
            best_candidate = candidate_indices[max_diff_idx]

            if hasattr(X, 'is_cuda') and X.is_cuda:
                counterfactuals[i] = X[best_candidate].clone()
            else:
                counterfactuals[i] = X_np[best_candidate]
        else:
            # 如果没有找到符合条件的样本，尝试扩大搜索范围
            expanded_candidates = []
            expanded_diffs = []

            # 在所有样本中寻找敏感属性差异足够大的样本
            for j in range(n_samples):
                if j == i:
                    continue

                other_sens = sensitive_matrix[j]
                sens_diff = hamming(current_sens.cpu().numpy(), other_sens.cpu().numpy()) * n_sensitive

                if sens_diff >= int(n_sensitive / 2):
                    expanded_candidates.append(j)
                    expanded_diffs.append(sens_diff)

            if expanded_candidates:
                # 选择特征最相似的
                feature_dists = [np.linalg.norm(X_np[i] - X_np[j]) for j in expanded_candidates]
                best_idx = np.argmin(feature_dists)

                if hasattr(X, 'is_cuda') and X.is_cuda:
                    counterfactuals[i] = X[expanded_candidates[best_idx]].clone()
                else:
                    counterfactuals[i] = X_np[expanded_candidates[best_idx]]
            else:
                # 如果仍然找不到，保持原样
                if hasattr(X, 'is_cuda') and X.is_cuda:
                    counterfactuals[i] = X[i].clone()
                else:
                    counterfactuals[i] = X_np[i]

    # 混合特征
    aug_emb = x.clone()
    for i, idx in enumerate(tqdm(idx_train, desc="Mixup in Distance")):
        x_c = counterfactuals[i]
        aug_emb[idx] = lambda_val * x[idx] + (1 - lambda_val) * x_c
    # if hasattr(X, 'is_cuda') and X.is_cuda:
    #     aug_emb = lambda_val * X + (1 - lambda_val) * counterfactuals
    # else:
    #     aug_emb = lambda_val * X_np + (1 - lambda_val) * counterfactuals
        # 如果需要返回PyTorch张量，可以转换为张量
        # aug_emb = torch.from_numpy(aug_emb).to(X.device) if hasattr(X, 'is_cuda') else torch.from_numpy(aug_emb)

    return aug_emb

def create_coarser_groups(X, sensitive_matrix, min_group_size):
    """创建更粗粒度的敏感属性组"""
    n_samples, n_sensitive = sensitive_matrix.shape
    coarse_groups = {}

    # 尝试不同的属性子集组合
    for subset_size in range(n_sensitive, 0, -1):
        # 这里简化实现，实际中可能需要更复杂的策略
        # 例如使用所有可能的属性子集组合

        # 使用前subset_size个属性进行分组
        for i in range(n_samples):
            key = ''.join(str(int(x)) for x in sensitive_matrix[i, :subset_size])
            if key not in coarse_groups:
                coarse_groups[key] = []
            coarse_groups[key].append(i)

        # 过滤掉太小的组
        valid_coarse_groups = {k: v for k, v in coarse_groups.items() if len(v) >= min_group_size}

        if len(valid_coarse_groups) >= 2:
            return valid_coarse_groups

        coarse_groups = {}

    # 如果所有尝试都失败，返回空字典
    return {}


def find_similar_group(current_sens, valid_groups, sensitive_matrix):
    """找到与当前敏感属性最相似的组"""
    max_similarity = -1
    best_group = None

    for key in valid_groups.keys():
        group_sens = np.array([int(c) for c in key])
        similarity = 1 - hamming(current_sens, group_sens)

        if similarity > max_similarity:
            max_similarity = similarity
            best_group = key

    return best_group

def hsic_linear(z, s):
    """
    线性核 HSIC（等价于 Pearson 相关性的扩展）
    快速向量化实现的线性核HSIC（等价于dCov统计量）
    z: [n, d] 节点表征矩阵
    s: [n, k] 敏感属性矩阵
    返回: 标量HSIC值
    """
    if s.dim() == 1:
        s = s.unsqueeze(1)  # 从 [batch_size] 变为 [batch_size, 1]
    n = z.size(0)
    # 中心化（关键：必须对每个特征单独中心化）
    z_c = z - z.mean(dim=0, keepdim=True)  # [n, d]
    s_c = s - s.mean(dim=0, keepdim=True)  # [n, k]

    # 计算协方差矩阵 [d, k]
    cov = torch.mm(z_c.t(), s_c)  # 等效于 z_c^T @ s_c
    # 计算HSIC: Frobenius范数平方 / (n-1)^2
    return torch.norm(cov, p='fro').pow(2) / ((n - 1) ** 2)


def hsic_gaussian(z, s, sigma=2.0):
    """
    高斯核HSIC（原始实现，注意O(n^2)复杂度）
    z: [n, d] 节点表征
    s: [n, k] 敏感属性
    sigma: 高斯核带宽参数
    返回: 标量HSIC值
    """
    if s.dim() == 1:
        s = s.unsqueeze(1)  # 从 [batch_size] 变为 [batch_size, 1]
    n = z.size(0)

    # 构造高斯核矩阵
    def gaussian_kernel(x, sigma):
        pairwise_dists = torch.cdist(x, x, p=2) ** 2
        return torch.exp(-pairwise_dists / (2 * sigma ** 2))

    # 计算核矩阵
    K_z = gaussian_kernel(z, sigma)  # [n, n]
    K_s = gaussian_kernel(s, sigma)  # [n, n]

    # 中心化矩阵 H
    H = torch.eye(n, device=z.device) - torch.ones(n, n, device=z.device) / n

    # 双重中心化核矩阵
    K_z_centered = H @ K_z @ H  # [n, n]

    # # 计算 HSIC: 1/n² * tr(H K_z H K_s)
    # hsic = torch.trace(H @ K_z @ H @ K_s) / (n ** 2)
    # 计算HSIC: trace(K_z_centered @ K_s) / n^2
    return torch.trace(K_z_centered @ K_s) / (n ** 2)

def hsic_mix(z, s, sigma=2.0):
    """
    高斯核HSIC（原始实现，注意O(n^2)复杂度）
    z: [n, d] 节点表征
    s: [n, k] 敏感属性
    sigma: 高斯核带宽参数
    返回: 标量HSIC值
    """
    if s.dim() == 1:
        s = s.unsqueeze(1)  # 从 [batch_size] 变为 [batch_size, 1]
    n = z.size(0)

    # 构造高斯核矩阵
    def gaussian_kernel(x, sigma):
        pairwise_dists = torch.cdist(x, x, p=2) ** 2
        return torch.exp(-pairwise_dists / (2 * sigma ** 2))

    def linear_kernel(x):
        # 线性核计算: K(x,y) = x·y，忽略sigma参数
        return torch.matmul(x, x.t())

    # 计算核矩阵
    K_z = gaussian_kernel(z, sigma)  # [n, n]
    K_s = linear_kernel(s)  # [n, n]

    # 中心化矩阵 H
    H = torch.eye(n, device=z.device) - torch.ones(n, n, device=z.device) / n

    # 双重中心化核矩阵
    K_z_centered = H @ K_z @ H  # [n, n]

    # # 计算 HSIC: 1/n² * tr(H K_z H K_s)
    # hsic = torch.trace(H @ K_z @ H @ K_s) / (n ** 2)
    # 计算HSIC: trace(K_z_centered @ K_s) / n^2
    return torch.trace(K_z_centered @ K_s) / (n ** 2)

#====基于敏感属性向量距离的边修改方法，生成Aprompt，替代原有的fair_edge_mask方法

def hamming_distance(s1, s2):
    """计算两个二值向量的汉明距离"""
    # 确保张量在CPU上并转换为numpy数组
    if isinstance(s1, torch.Tensor):
        s1 = s1.cpu().numpy()
    if isinstance(s2, torch.Tensor):
        s2 = s2.cpu().numpy()
    # return np.sum(np.abs(s1 - s2))
    return np.sum(s1 != s2)


def compute_edge_distances(sensitive_attributes, edges):
    """计算每条边涉及的两个节点之间的敏感属性距离"""
    # 处理敏感属性，确保在CPU上
    if isinstance(sensitive_attributes, torch.Tensor):
        sensitive_attributes = sensitive_attributes.cpu().numpy()

    # 转置敏感属性，使每行对应一个节点的敏感属性
    sensitive_attributes = sensitive_attributes.T
    edge_distances = []

    # 对每条边计算汉明距离，添加进度条
    for u, v in tqdm(edges, desc="计算边距离", unit="条边"):
        dist = hamming_distance(sensitive_attributes[u], sensitive_attributes[v])
        edge_distances.append(dist)

    return np.array(edge_distances)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def edge_probabilities(r, alpha):
    """
    计算加边和删边概率
    r: d/k，原基准概率（范围[0,1]）
    alpha: 敏感度参数（alpha>0）
    """
    x = alpha * (2 * r - 1)  # 映射到sigmoid的输入
    p_add = sigmoid(x)
    p_remove = 1 - p_add
    return p_add, p_remove

def generate_masks(adj_coo, k, n_nodes, sensitive_attributes,
                   remove_ratio=0.2,  add_ratio=0.2, alpha=10):  # 提高sigmoid敏感度):
    """生成添加边和删除边的掩码（使用边列表而非矩阵）
    参数:
        adj_coo: SciPy COO格式的邻接矩阵
        k: 敏感属性数量（用于距离归一化）
        n_nodes: 节点总数
        sensitive_attributes: 敏感属性矩阵 [n_nodes, num_sens]
        remove_ratio: 删除边占总边数的比例（0-1之间）
        add_ratio: 添加边占总边数的比例（0-1之间）
        alpha: sigmoid函数的敏感度参数
        """
    # 1. 预处理边集（去重，只保留u <= v的无向边）
    edges = list(zip(adj_coo.row, adj_coo.col))
    # 存储无向边的集合（u <= v避免重复）
    edge_set = set((u, v) for u, v in edges if u <= v)
    # 网络总边数（去重后）
    total_edges = len(edge_set)
    if total_edges == 0:
        return [], []
    # 处理敏感属性，确保格式正确
    sensitive_attributes = sensitive_attributes.T  # 转置使每行对应一个节点的属性 得到（67769,16）
    if isinstance(sensitive_attributes, torch.Tensor):
        sensitive_attributes = sensitive_attributes.cpu().numpy()


    # 2. 计算需要删除和添加的边数量（基于总边数的比例）
    num_remove = int(total_edges * remove_ratio)  # 目标删除边数
    num_add = int(total_edges * add_ratio)  # 目标添加边数
    num_remove = max(1, num_remove)  # 至少处理1条边（避免0）
    num_add = max(1, num_add)

    # --------------------------
    # 3. 随机选择候选删除边并计算距离（降低复杂度）
    # --------------------------
    remove_edges = []
    # 从去重边集中随机选择候选删除边（数量为目标的1.2倍，避免概率筛选后不足）
    edge_list = list(edge_set)
    np.random.shuffle(edge_list)
    candidate_remove_edges = edge_list[:min(int(num_remove * 1.2), total_edges)]

    # candidate_remove_edges = list(np.random.choice(list(edge_set),
    #                                                size=min(int(num_remove * 1.2), total_edges),
    #                                                replace=False))
    use_sigmoid_prob=True
    # alpha=5
    # # 只计算候选删除边的距离并判断是否删除
    for u, v in tqdm(candidate_remove_edges, desc="处理删除边", unit="条"):
        # 计算当前边的敏感属性距离（仅计算候选边，降低复杂度）
        dist = hamming_distance(sensitive_attributes[u], sensitive_attributes[v])
        normalized_dist = dist / k if k != 0 else 0
        remove_prob = 1 - normalized_dist
        if use_sigmoid_prob: #使用sigmoid概率，参数alpha控制敏感数，alpha越大敏感数越高（趋近阶跃函数），可取5,10,20
            x=alpha*(2*normalized_dist-1)
            remove_prob=1-sigmoid(x)
        # 按概率删除，直到达到目标数量
        if np.random.rand() < remove_prob and len(remove_edges) < num_remove:
            remove_edges.append((u, v))
            if u != v:  # 非自环添加对称边
                remove_edges.append((v, u))

    # --------------------------
    # 4. 随机选择候选添加边并计算距离（降低复杂度）
    # --------------------------
    add_edges = []
    # edge_set_list = list(edge_set)  # 转换为列表方便操作
    max_possible_non_edges = n_nodes * (n_nodes - 1) // 2 - total_edges
    if max_possible_non_edges <= 0:
        return remove_edges, add_edges  # 无可用非边
    # 候选添加边数量为目标的1.2倍
    candidate_add_size = min(int(num_add * 1.2), max_possible_non_edges)
    sampled_non_edges = []
    # sample_size = min(num_edges_to_add, max_possible_non_edges)

    # if sample_size <= 0:
    #     tqdm.write("没有可添加的非边")
    #     return remove_edges, add_edges

    # 随机采样负边
    # tqdm.write(f"从{max_possible_non_edges}个非边中随机采样{sample_size}个...")
    sampled_non_edges = []
    attempts = 0
    max_attempts = candidate_add_size * 10  # 最大尝试次数

    while len(sampled_non_edges) < candidate_add_size and attempts < max_attempts:
        u = np.random.randint(0, n_nodes)
        v = np.random.randint(0, n_nodes)

        # 确保u < v（避免重复），非自环，且不在现有边集中
        if u < v and (u, v) not in edge_set:
            sampled_non_edges.append((u, v))
        attempts += 1

    # 计算采样负边的距离
    tqdm.write("计算负边距离...")
    # non_edge_distances = []
    # for u, v in tqdm(sampled_non_edges, desc="计算负边距离", unit="条边"):
    #     dist = hamming_distance(sensitive_attributes[u], sensitive_attributes[v])
    #     non_edge_distances.append(dist)

    # 计算候选添加边的距离并判断是否添加
    for u, v in tqdm(sampled_non_edges, desc="处理添加边", unit="条"):
        # 仅计算候选添加边的距离
        dist = hamming_distance(sensitive_attributes[u], sensitive_attributes[v])
        add_prob = dist / k if k != 0 else 0
        if use_sigmoid_prob: #使用sigmoid概率，参数alpha控制敏感数，alpha越大敏感数越高（趋近阶跃函数），可取5,10,20
            x = alpha * (2 * add_prob - 1)
            add_prob = sigmoid(x)
        # 按概率添加，直到达到目标数量
        if np.random.rand() < add_prob and len(add_edges) < num_add:
            add_edges.append((u, v))
            if u != v:  # 添加对称边（无向图）
                add_edges.append((v, u))
    return remove_edges, add_edges


def modify_adj_matrix(adj_coo, remove_edges, add_edges):
    """根据边列表修改邻接矩阵"""
    # 将COO矩阵转换为边集
    edges = set(zip(adj_coo.row, adj_coo.col))

    # 删除边
    for u, v in tqdm(remove_edges, desc="删除边", unit="条边"):
        if (u, v) in edges:
            edges.remove((u, v))

    # 添加边
    for u, v in tqdm(add_edges, desc="添加边", unit="条边"):
        edges.add((u, v))

    # 转换回COO格式
    rows, cols = zip(*edges) if edges else ([], [])
    return coo_matrix((np.ones(len(rows)), (rows, cols)),
                                   shape=adj_coo.shape,
                                   dtype=np.int32)


def edge_modification(args, data):
    # adj = data.adj.tocoo()  # 保持稀疏格式
    # 统一处理：将 data.adj 转换为 SciPy COO 稀疏矩阵
    if isinstance(data.adj, torch.Tensor):
        if data.adj.is_sparse:
            # PyTorch 稀疏张量 → SciPy COO
            adj_coo = data.adj.coalesce()  # 先合并重复边
            adj = coo_matrix((
                adj_coo.values().cpu().numpy(),  # 非零值
                (adj_coo.indices()[0].cpu().numpy(),  # 行索引
                 adj_coo.indices()[1].cpu().numpy())  # 列索引
            ), shape=adj_coo.shape)
        else:
            # PyTorch 稠密张量 → SciPy COO
            adj_np = data.adj.cpu().numpy()
            adj = sp.coo_matrix(adj_np)
    elif isinstance(data.adj, sp.spmatrix):
        # 已经是 SciPy 稀疏矩阵，转为 COO 格式
        adj = data.adj.tocoo()
    else:
        raise TypeError(f"不支持的 adj 类型: {type(data.adj)}")

    # 1. 计算基本参数并生成缓存文件名
    total_edges = adj.nnz  # 总边数
    sens_list = data.sens_list
    k = len(sens_list)  # 敏感属性数量

    # 构建缓存文件名，与edge_rewiring保持一致的命名风格
    sigmoid_flag = "sigmoid" if hasattr(args, 'use_sigmoid_prob') and args.use_sigmoid_prob else "linear"
    train_flag = "train" if hasattr(args, 'only_train') and args.only_train else "all"

    # 包含关键参数：数据集、增删比例、alpha值、概率类型、节点范围
    filename = f"modified_edges_{args.dataset}_add_{args.add_ratio}_rm_{args.remove_ratio}_alpha_{args.alpha}_{sigmoid_flag}_{train_flag}.pt"
    cache_path = os.path.join(args.cache_dir, filename)

    # 2. 检查缓存文件是否存在，存在则直接读取
    if os.path.exists(cache_path):
        print(f"加载预计算的修改边从 {cache_path}")
        return torch.load(cache_path, map_location=args.device)

    edges = list(zip(adj.row, adj.col))
    sens_list = data.sens_list
    sens_list_stack = torch.stack(sens_list, dim=0)
    k = len(sens_list) # 敏感属性数量
    n_nodes = adj.shape[0]  # 节点数量

    # 计算每条边的距离
    # edge_distances = compute_edge_distances(sens_list_stack, edges)

    # 生成要删除和添加的边列表（而非完整矩阵）
    remove_edges, add_edges = generate_masks(adj, k, n_nodes,sens_list_stack,remove_ratio=args.remove_ratio,
                                             add_ratio=args.add_ratio,alpha=args.alpha)

    # 修改邻接矩阵
    modified_adj = modify_adj_matrix(adj, remove_edges, add_edges)

    # 构建修改后的边索引（PyG格式）
    modified_edge = torch.tensor([modified_adj.row, modified_adj.col],
                                 dtype=torch.long,
                                 device=args.device)


    os.makedirs(args.cache_dir, exist_ok=True)  # 确保缓存目录存在
    torch.save(modified_edge, cache_path)
    print(f"Saved rewired edges to {cache_path}")

    return modified_edge
