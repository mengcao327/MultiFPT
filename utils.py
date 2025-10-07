import numpy as np
import torch
import torch.nn.functional as F
import math
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from scipy.sparse import coo_matrix
from tqdm import tqdm
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import hamming
import random
from scipy.special import expit  # For sigmoid function
import os


def fixed_prompt(x, idx_train, sens_list, lambda_val=0.5, verbose=False):
    """Optimized fixed prompt function for large-scale graph data"""
    return _distance_prompt(x, idx_train, sens_list, lambda_val, verbose)


def _distance_prompt(x, idx_train, sens_list, lambda_val, verbose):
    """Optimized distance prompt processing"""
    # Only process training samples
    train_idx = idx_train
    train_emb = x[train_idx]

    # Process sensitive attributes
    full_sens = torch.stack(sens_list, dim=1)
    train_sens = full_sens[train_idx]

    if train_sens.dim() == 1:
        train_sens = train_sens.unsqueeze(1)

    num_train = len(train_idx)

    # 1. Use more efficient Hamming distance calculation
    # For binary attributes, Hamming distance equals count of differing positions
    diff = train_sens.unsqueeze(1) != train_sens.unsqueeze(0)
    D_attr = diff.sum(dim=2).float()  # Sum over attribute dimensions

    # Set diagonal to minimum value to avoid self-matching
    D_attr.fill_diagonal_(0)

    # 2. Batch find maximum distance samples
    max_distance_indices = torch.argmax(D_attr, dim=1)

    # 3. Batch mix features
    aug_emb = x.clone()
    for i, idx in enumerate(tqdm(train_idx, desc="Mixup in Distance", disable=not verbose)):
        x_c = train_emb[max_distance_indices[i]]
        aug_emb[idx] = lambda_val * x[idx] + (1 - lambda_val) * x_c

    return aug_emb


def _multi_sens_nearest_neighbor_prompt(x, idx_train, sens_list, lambda_val, k=5):
    """
    Counterfactual generation using nearest neighbors for multiple binary sensitive attributes

    Args:
        x: Feature matrix (n_samples, n_features)
        idx_train: Training indices
        sens_list: List of sensitive attributes
        lambda_val: Mixup parameter
        k: Number of nearest neighbors to consider

    Returns:
        Augmented feature matrix
    """
    X = x[idx_train]
    # Ensure X is on CPU for NearestNeighbors
    X_np = X.cpu().numpy() if X.is_cuda else X

    # Process sensitive attributes
    sensitive_full = torch.stack(sens_list, dim=1)
    sensitive_matrix = sensitive_full[idx_train]
    n_samples, n_sensitive = sensitive_matrix.shape

    # Create zero matrix with same device and type as X
    if X.is_cuda:
        counterfactuals = torch.zeros_like(X)
    else:
        counterfactuals = np.zeros_like(X_np)

    # Find k nearest neighbors based on feature similarity
    nbrs = NearestNeighbors(n_neighbors=k + 1, algorithm='ball_tree').fit(X_np)
    distances, indices = nbrs.kneighbors(X_np)

    for i in tqdm(range(n_samples), desc="Finding Nearest Neighbors"):
        current_sens = sensitive_matrix[i]

        # Find samples with sufficient sensitive attribute differences in neighbors
        candidate_indices = []
        candidate_diffs = []

        for j in range(1, k + 1):  # Skip self (index 0)
            neighbor_idx = indices[i, j]
            neighbor_sens = sensitive_matrix[neighbor_idx]

            # Calculate sensitive attribute difference (Hamming distance)
            sens_diff = hamming(current_sens.cpu().numpy(), neighbor_sens.cpu().numpy()) * n_sensitive

            # Only consider samples with sufficient differences
            if sens_diff >= int(n_sensitive / 2):
                candidate_indices.append(neighbor_idx)
                candidate_diffs.append(sens_diff)

        # If qualified candidate samples exist
        if candidate_indices:
            # Select sample with maximum sensitive attribute difference
            max_diff_idx = np.argmax(candidate_diffs)
            best_candidate = candidate_indices[max_diff_idx]

            if X.is_cuda:
                counterfactuals[i] = X[best_candidate].clone()
            else:
                counterfactuals[i] = X_np[best_candidate]
        else:
            # If no qualified samples found, try expanding search range
            expanded_candidates = []
            expanded_diffs = []

            # Find samples with sufficient sensitive attribute differences in all samples
            for j in range(n_samples):
                if j == i:
                    continue

                other_sens = sensitive_matrix[j]
                sens_diff = hamming(current_sens.cpu().numpy(), other_sens.cpu().numpy()) * n_sensitive

                if sens_diff >= int(n_sensitive / 2):
                    expanded_candidates.append(j)
                    expanded_diffs.append(sens_diff)

            if expanded_candidates:
                # Select most feature-similar sample
                feature_dists = [np.linalg.norm(X_np[i] - X_np[j]) for j in expanded_candidates]
                best_idx = np.argmin(feature_dists)

                if X.is_cuda:
                    counterfactuals[i] = X[expanded_candidates[best_idx]].clone()
                else:
                    counterfactuals[i] = X_np[expanded_candidates[best_idx]]
            else:
                # If still not found, keep original
                if X.is_cuda:
                    counterfactuals[i] = X[i].clone()
                else:
                    counterfactuals[i] = X_np[i]

    # Mix features
    aug_emb = x.clone()
    for i, idx in enumerate(tqdm(idx_train, desc="Mixup in Distance")):
        x_c = counterfactuals[i]
        aug_emb[idx] = lambda_val * x[idx] + (1 - lambda_val) * x_c

    return aug_emb


def create_coarser_groups(X, sensitive_matrix, min_group_size):
    """Create coarser-grained sensitive attribute groups"""
    n_samples, n_sensitive = sensitive_matrix.shape
    coarse_groups = {}

    # Try different attribute subset combinations
    for subset_size in range(n_sensitive, 0, -1):
        # Simplified implementation - in practice may need more complex strategies

        # Group using first subset_size attributes
        for i in range(n_samples):
            key = ''.join(str(int(x)) for x in sensitive_matrix[i, :subset_size])
            if key not in coarse_groups:
                coarse_groups[key] = []
            coarse_groups[key].append(i)

        # Filter out groups that are too small
        valid_coarse_groups = {k: v for k, v in coarse_groups.items() if len(v) >= min_group_size}

        if len(valid_coarse_groups) >= 2:
            return valid_coarse_groups

        coarse_groups = {}

    # Return empty dict if all attempts fail
    return {}


def find_similar_group(current_sens, valid_groups, sensitive_matrix):
    """Find group most similar to current sensitive attributes"""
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
    Linear kernel HSIC (equivalent to extension of Pearson correlation)

    Args:
        z: [n, d] Node representation matrix
        s: [n, k] Sensitive attribute matrix

    Returns:
        Scalar HSIC value
    """
    if s.dim() == 1:
        s = s.unsqueeze(1)  # Convert from [batch_size] to [batch_size, 1]
    n = z.size(0)

    # Centralization (key: must center each feature separately)
    z_c = z - z.mean(dim=0, keepdim=True)  # [n, d]
    s_c = s - s.mean(dim=0, keepdim=True)  # [n, k]

    # Compute covariance matrix [d, k]
    cov = torch.mm(z_c.t(), s_c)  # Equivalent to z_c^T @ s_c

    # Compute HSIC: Frobenius norm squared / (n-1)^2
    return torch.norm(cov, p='fro').pow(2) / ((n - 1) ** 2)


def hsic_gaussian(z, s, sigma=2.0):
    """
    Gaussian kernel HSIC (original implementation, O(n^2) complexity)

    Args:
        z: [n, d] Node representations
        s: [n, k] Sensitive attributes
        sigma: Gaussian kernel bandwidth parameter

    Returns:
        Scalar HSIC value
    """
    if s.dim() == 1:
        s = s.unsqueeze(1)  # Convert from [batch_size] to [batch_size, 1]
    n = z.size(0)

    def gaussian_kernel(x, sigma):
        """Compute Gaussian kernel matrix"""
        pairwise_dists = torch.cdist(x, x, p=2) ** 2
        return torch.exp(-pairwise_dists / (2 * sigma ** 2))

    # Compute kernel matrices
    K_z = gaussian_kernel(z, sigma)  # [n, n]
    K_s = gaussian_kernel(s, sigma)  # [n, n]

    # Centering matrix H
    H = torch.eye(n, device=z.device) - torch.ones(n, n, device=z.device) / n

    # Double-center kernel matrices
    K_z_centered = H @ K_z @ H  # [n, n]

    # Compute HSIC: trace(K_z_centered @ K_s) / n^2
    return torch.trace(K_z_centered @ K_s) / (n ** 2)


def hsic_mix(z, s, sigma=2.0):
    """
    Mixed kernel HSIC (Gaussian for z, linear for s)

    Args:
        z: [n, d] Node representations
        s: [n, k] Sensitive attributes
        sigma: Gaussian kernel bandwidth parameter

    Returns:
        Scalar HSIC value
    """
    if s.dim() == 1:
        s = s.unsqueeze(1)  # Convert from [batch_size] to [batch_size, 1]
    n = z.size(0)

    def gaussian_kernel(x, sigma):
        """Compute Gaussian kernel matrix"""
        pairwise_dists = torch.cdist(x, x, p=2) ** 2
        return torch.exp(-pairwise_dists / (2 * sigma ** 2))

    def linear_kernel(x):
        """Compute linear kernel matrix: K(x,y) = x·y"""
        return torch.matmul(x, x.t())

    # Compute kernel matrices
    K_z = gaussian_kernel(z, sigma)  # [n, n]
    K_s = linear_kernel(s)  # [n, n]

    # Centering matrix H
    H = torch.eye(n, device=z.device) - torch.ones(n, n, device=z.device) / n

    # Double-center kernel matrices
    K_z_centered = H @ K_z @ H  # [n, n]

    # Compute HSIC: trace(K_z_centered @ K_s) / n^2
    return torch.trace(K_z_centered @ K_s) / (n ** 2)


def hamming_distance(s1, s2):
    """Calculate Hamming distance between two binary vectors"""
    # Ensure tensors are on CPU and convert to numpy arrays
    if isinstance(s1, torch.Tensor):
        s1 = s1.cpu().numpy()
    if isinstance(s2, torch.Tensor):
        s2 = s2.cpu().numpy()
    return np.sum(s1 != s2)


def compute_edge_distances(sensitive_attributes, edges):
    """Calculate sensitive attribute distances for each edge"""
    # Process sensitive attributes, ensure on CPU
    if isinstance(sensitive_attributes, torch.Tensor):
        sensitive_attributes = sensitive_attributes.cpu().numpy()

    # Transpose sensitive attributes so each row corresponds to a node's attributes
    sensitive_attributes = sensitive_attributes.T
    edge_distances = []

    # Calculate Hamming distance for each edge with progress bar
    for u, v in tqdm(edges, desc="Calculating Edge Distances", unit="edges"):
        dist = hamming_distance(sensitive_attributes[u], sensitive_attributes[v])
        edge_distances.append(dist)

    return np.array(edge_distances)


def sigmoid(x):
    """Sigmoid function"""
    return 1 / (1 + np.exp(-x))


def edge_probabilities(r, alpha):
    """
    Calculate edge addition and removal probabilities

    Args:
        r: d/k, original baseline probability (range [0,1])
        alpha: Sensitivity parameter (alpha > 0)

    Returns:
        Addition probability, removal probability
    """
    x = alpha * (2 * r - 1)  # Map to sigmoid input
    p_add = sigmoid(x)
    p_remove = 1 - p_add
    return p_add, p_remove


def generate_masks(adj_coo, k, n_nodes, sensitive_attributes, remove_ratio=0.2,
                   add_ratio=0.2, alpha=10):
    """
    Generate edge addition and removal masks using edge lists

    Args:
        adj_coo: Adjacency matrix in SciPy COO format
        k: Number of sensitive attributes (for distance normalization)
        n_nodes: Total number of nodes
        sensitive_attributes: Sensitive attribute matrix [n_nodes, num_sens]
        remove_ratio: Ratio of edges to remove (0-1)
        add_ratio: Ratio of edges to add (0-1)
        alpha: Sigmoid function sensitivity parameter
    """
    # 1. Preprocess edge set (deduplicate, keep only u <= v undirected edges)
    edges = list(zip(adj_coo.row, adj_coo.col))
    # Store undirected edge set (u <= v to avoid duplicates)
    edge_set = set((u, v) for u, v in edges if u <= v)
    # Total network edges (after deduplication)
    total_edges = len(edge_set)
    if total_edges == 0:
        return [], []

    # Process sensitive attributes, ensure correct format
    sensitive_attributes = sensitive_attributes.T  # Transpose so each row corresponds to a node's attributes
    if isinstance(sensitive_attributes, torch.Tensor):
        sensitive_attributes = sensitive_attributes.cpu().numpy()

    # 2. Calculate number of edges to remove and add (based on total edge ratio)
    num_remove = int(total_edges * remove_ratio)  # Target removal count
    num_add = int(total_edges * add_ratio)  # Target addition count
    num_remove = max(1, num_remove)  # Process at least 1 edge
    num_add = max(1, num_add)

    # --------------------------
    # 3. Randomly select candidate removal edges and calculate distances
    # --------------------------
    remove_edges = []
    # Randomly select candidate removal edges from deduplicated edge set
    edge_list = list(edge_set)
    np.random.shuffle(edge_list)
    candidate_remove_edges = edge_list[:min(int(num_remove * 1.2), total_edges)]

    use_sigmoid_prob = True

    # Calculate distances only for candidate removal edges and decide whether to remove
    for u, v in tqdm(candidate_remove_edges, desc="Processing Removal Edges", unit="edges"):
        # Calculate sensitive attribute distance for current edge
        dist = hamming_distance(sensitive_attributes[u], sensitive_attributes[v])
        normalized_dist = dist / k if k != 0 else 0
        remove_prob = 1 - normalized_dist

        if use_sigmoid_prob:
            x = alpha * (2 * normalized_dist - 1)
            remove_prob = 1 - sigmoid(x)

        # Remove with probability until target count is reached
        if np.random.rand() < remove_prob and len(remove_edges) < num_remove:
            remove_edges.append((u, v))
            if u != v:  # Add symmetric edge for non-self-loops
                remove_edges.append((v, u))

    # --------------------------
    # 4. Randomly select candidate addition edges and calculate distances
    # --------------------------
    add_edges = []
    max_possible_non_edges = n_nodes * (n_nodes - 1) // 2 - total_edges
    if max_possible_non_edges <= 0:
        return remove_edges, add_edges  # No available non-edges

    # Candidate addition edge count is 1.2 times target
    candidate_add_size = min(int(num_add * 1.2), max_possible_non_edges)
    sampled_non_edges = []
    attempts = 0
    max_attempts = candidate_add_size * 10  # Maximum attempt count

    while len(sampled_non_edges) < candidate_add_size and attempts < max_attempts:
        u = np.random.randint(0, n_nodes)
        v = np.random.randint(0, n_nodes)

        # Ensure u < v (avoid duplicates), not self-loop, and not in existing edge set
        if u < v and (u, v) not in edge_set:
            sampled_non_edges.append((u, v))
        attempts += 1

    # Calculate distances for candidate addition edges and decide whether to add
    for u, v in tqdm(sampled_non_edges, desc="Processing Addition Edges", unit="edges"):
        # Calculate distance only for candidate addition edges
        dist = hamming_distance(sensitive_attributes[u], sensitive_attributes[v])
        add_prob = dist / k if k != 0 else 0

        if use_sigmoid_prob:
            x = alpha * (2 * add_prob - 1)
            add_prob = sigmoid(x)

        # Add with probability until target count is reached
        if np.random.rand() < add_prob and len(add_edges) < num_add:
            add_edges.append((u, v))
            if u != v:  # Add symmetric edge (undirected graph)
                add_edges.append((v, u))

    return remove_edges, add_edges


def modify_adj_matrix(adj_coo, remove_edges, add_edges):
    """Modify adjacency matrix based on edge lists"""
    # Convert COO matrix to edge set
    edges = set(zip(adj_coo.row, adj_coo.col))

    # Remove edges
    for u, v in tqdm(remove_edges, desc="Removing Edges", unit="edges"):
        if (u, v) in edges:
            edges.remove((u, v))

    # Add edges
    for u, v in tqdm(add_edges, desc="Adding Edges", unit="edges"):
        edges.add((u, v))

    # Convert back to COO format
    rows, cols = zip(*edges) if edges else ([], [])
    return coo_matrix(
        (np.ones(len(rows)), (rows, cols)),
        shape=adj_coo.shape,
        dtype=np.int32
    )


def edge_modification(args, data):
    """Main edge modification function with caching support"""
    # Unified processing: convert data.adj to SciPy COO sparse matrix
    if isinstance(data.adj, torch.Tensor):
        if data.adj.is_sparse:
            # PyTorch sparse tensor → SciPy COO
            adj_coo = data.adj.coalesce()  # First merge duplicate edges
            adj = coo_matrix((
                adj_coo.values().cpu().numpy(),  # Non-zero values
                (adj_coo.indices()[0].cpu().numpy(),  # Row indices
                 adj_coo.indices()[1].cpu().numpy())  # Column indices
            ), shape=adj_coo.shape)
        else:
            # PyTorch dense tensor → SciPy COO
            adj_np = data.adj.cpu().numpy()
            adj = sp.coo_matrix(adj_np)
    elif isinstance(data.adj, sp.spmatrix):
        # Already SciPy sparse matrix, convert to COO format
        adj = data.adj.tocoo()
    else:
        raise TypeError(f"Unsupported adj type: {type(data.adj)}")

    # 1. Calculate basic parameters and generate cache filename
    total_edges = adj.nnz  # Total edge count
    sens_list = data.sens_list
    k = len(sens_list)  # Number of sensitive attributes

    # Build cache filename with consistent naming style
    sigmoid_flag = "sigmoid" if getattr(args, 'use_sigmoid_prob', False) else "linear"
    train_flag = "train" if getattr(args, 'only_train', False) else "all"

    # Include key parameters: dataset, add/remove ratios, alpha value, probability type, node range
    filename = (f"modified_edges_{args.dataset}_add_{args.add_ratio}_rm_"
                f"{args.remove_ratio}_alpha_{args.alpha}_{sigmoid_flag}_{train_flag}.pt")
    cache_path = os.path.join(args.cache_dir, filename)

    # 2. Check if cache file exists, load directly if it does
    if os.path.exists(cache_path):
        print(f"Loading pre-computed modified edges from {cache_path}")
        return torch.load(cache_path, map_location=args.device)

    edges = list(zip(adj.row, adj.col))
    sens_list_stack = torch.stack(sens_list, dim=0)
    k = len(sens_list)  # Number of sensitive attributes
    n_nodes = adj.shape[0]  # Number of nodes

    # Generate lists of edges to remove and add
    remove_edges, add_edges = generate_masks(
        adj, k, n_nodes, sens_list_stack,
        remove_ratio=args.remove_ratio,
        add_ratio=args.add_ratio,
        alpha=args.alpha
    )

    # Modify adjacency matrix
    modified_adj = modify_adj_matrix(adj, remove_edges, add_edges)

    # Build modified edge index (PyG format)
    modified_edge = torch.tensor(
        [modified_adj.row, modified_adj.col],
        dtype=torch.long,
        device=args.device
    )

    # Save to cache
    os.makedirs(args.cache_dir, exist_ok=True)
    torch.save(modified_edge, cache_path)
    print(f"Saved rewired edges to {cache_path}")

    return modified_edge