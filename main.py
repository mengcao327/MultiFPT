import torch
import numpy as np
import random
import argparse
import os
import pandas as pd
import time
from utils import edge_modification
from multifpt.datasets import (Nba, Pokec_z, Pokec_n,Bail, Credit)
from torch_geometric.data import Data
from multifpt.debiasing import MultiFPT
from multifpt.debiasing.MultiFPT import PreTrainedGNN

os.environ["WANDB_PROXY"] = "http://127.0.0.1:26335"


def setup_seed(seed):
    """Set random seeds to ensure reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def load_pretrained_gnn(gnn_path, in_channels, hidden_dim, num_layers, model_type, device):
    """Load pre-trained GNN"""
    gnn = PreTrainedGNN(in_channels, hidden_dim, num_layers, model_type).to(device)
    gnn.load_state_dict(torch.load(gnn_path, map_location=torch.device(device)))
    return gnn


def count_trainable_parameters(model):
    """Calculate the number of trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main(args):
    all_train_times = []
    all_results = []

    print(f"Starting experiment, dataset: {args.dataset}, number of runs: {args.runs}")
    # Run experiment multiple times
    for run in range(args.runs):
        print(f"\n===== Run {run + 1}/{args.runs} =====")

        # Use incremental fixed random seeds
        current_seed = args.seed + run
        setup_seed(current_seed)
        print(f"Setting random seed: {current_seed}")
        dataset_mapping = {
            'nba': Nba,
            'pokec_z': Pokec_z,
            'pokec_n': Pokec_n,
            'bail': Bail,
            'credit': Credit,
        }

        # Check if dataset is supported
        if args.dataset not in dataset_mapping:
            raise ValueError(f"Unsupported dataset: {args.dataset}. "
                             f"Supported datasets include: {list(dataset_mapping.keys())}")

        # Load dataset
        print(f"Loading dataset: {args.dataset}")
        dataset = dataset_mapping[args.dataset]()
        adj, feats, idx_train, idx_val, idx_test, labels, sens_list, sens_idx, idx_sens_train = (
            dataset.adj(),
            dataset.features(),
            dataset.idx_train(),
            dataset.idx_val(),
            dataset.idx_test(),
            dataset.labels(),
            dataset.sens_list(),
            dataset.sens_idx(),
            dataset.idx_sens_train()
        )

        # Process edge index
        if adj.is_sparse:
            # Critical fix: Merge duplicate non-zero elements
            adj_coalesced = adj.coalesce()  # Merged elements with same coordinates will be summed
            # Get merged indices
            indices = adj_coalesced.indices()  # Shape: [2, num_edges]
            edge_index = indices.long()
        else:
            edge_index = adj.nonzero().t().contiguous().long()

        sens = sens_list[0]
        for i in range(len(sens_list)):
            sens_list[i] = sens_list[i].to(args.device)

        data = Data(
            x=feats.to(args.device),
            edge_index=edge_index.to(args.device),
            input_dim=feats.shape[1],
            train_mask=idx_train,
            val_mask=idx_val,
            test_mask=idx_test,
            y=labels.to(args.device),
            sens=sens.to(args.device),
            sens_list=sens_list,
            adj=adj
        )
        in_channels = data.x.shape[1]
        num_nodes = data.x.shape[0]

        if not hasattr(args, 'cache_dir'):
            args.cache_dir = "./rewire_cache"  # Default cache directory
        data.edge_index = edge_modification(args, data)

        # Load pre-trained GNN
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        gnn_path = f'pretrained_gnn/{args.dataset}_{args.pretrained_gnn}_{args.pretrain_method}.pt'
        pretrained_gnn = load_pretrained_gnn(
            gnn_path,
            in_channels,
            args.hidden_dim,
            args.num_layers,
            args.pretrained_gnn,
            device
        )

        model = MultiFPT(
            args=args,
            pretrained_gnn=pretrained_gnn,
            in_channels=in_channels,
            hidden_dim=args.hidden_dim
        ).to(device)

        # Calculate number of trainable parameters
        trainable_params = count_trainable_parameters(model)
        print(f"Number of trainable parameters: {trainable_params}")

        start_time = time.time()
        epoch_times = []
        model, epoch_times = model.fit(
            x=data.x,
            edge_index=data.edge_index,
            labels=data.y,
            sens=data.sens,  # Sensitive attribute
            sens_list=data.sens_list,
            idx_train=data.train_mask,
            idx_val=data.val_mask,
            device=device,
            epoch_times=epoch_times
        )

        train_time = time.time() - start_time
        all_train_times.append(train_time)

        if epoch_times:
            avg_epoch_time = sum(epoch_times) / len(epoch_times)
        else:
            # Estimate using total time divided by number of epochs if no per-epoch times recorded
            avg_epoch_time = train_time / args.epochs
        print(f"Training completed, time elapsed: {train_time:.2f}s, average epoch time: {avg_epoch_time:.4f}s")

        test_results = model.test(
            x=data.x,
            edge_index=data.edge_index,
            labels=data.y,
            sens=data.sens,
            sens_list=data.sens_list,
            idx_test=data.test_mask
        )

        # Print current run results
        print(f"Test results - Accuracy: {test_results['ACC']:.4f}, "
              f"AUC: {test_results['AUCROC']:.4f},")
        print("\n=== Fairness Metrics ===")
        for i, (sp, eo) in enumerate(zip(test_results['SP'], test_results['EO'])):
            print(f"Statistical Parity difference (SP_{i}): {sp:.4f}")
            print(f"Equal Opportunity difference (EO_{i}): {eo:.4f}")

        # Save current run results
        run_result = {
            'Run': run + 1,
            'Seed': current_seed,
            'ACC': test_results['ACC'],
            'AUCROC': test_results['AUCROC'],
            'F1': test_results['F1'],
            'train_time': train_time,
            'trainable_params': trainable_params,  # Added: number of trainable parameters
            'avg_epoch_time': avg_epoch_time  # Added: average time per epoch
        }

        mean_SP_all = 0
        mean_EO_all = 0
        # Store fairness metrics (create separate columns for each sensitive attribute)
        for i, (sp, eo) in enumerate(zip(test_results['SP'], test_results['EO'])):
            run_result[f'SP_{i}'] = sp
            run_result[f'EO_{i}'] = eo
            mean_SP_all += sp
            mean_EO_all += eo
        mean_SP_all = mean_SP_all / (i + 1)
        mean_EO_all = mean_EO_all / (i + 1)
        run_result[f'mean_SP_all'] = mean_SP_all
        run_result[f'mean_EO_all'] = mean_EO_all

        # Store cross fairness metrics
        if 'cross_sens_pairs' in test_results:
            for i, sens_pair in enumerate(test_results['cross_sens_pairs']):
                a, b = sens_pair
                pair_key = f"cross_{a}_{b}"

                # Store group metrics
                group_metrics = test_results['cross_group_metrics'][i]
                for group_id, metrics in group_metrics.items():
                    run_result[f'{pair_key}_group_{group_id}_PR'] = metrics['PR']
                    run_result[f'{pair_key}_group_{group_id}_TPR'] = metrics['TPR']
                    run_result[f'{pair_key}_group_{group_id}_size'] = metrics['size']

                # Store DP differences
                dp_metrics = test_results['cross_dp_metrics'][i]
                for pair_name, value in dp_metrics.items():
                    run_result[f'{pair_key}_dp_{pair_name}'] = value

                # Store EO differences
                eo_metrics = test_results['cross_eo_metrics'][i]
                for pair_name, value in eo_metrics.items():
                    run_result[f'{pair_key}_eo_{pair_name}'] = value

                # Calculate and store overall metrics
                dp_values = list(dp_metrics.values())
                eo_values = list(eo_metrics.values())

                run_result[f'{pair_key}_dp_mean'] = np.mean(dp_values) if dp_values else 0
                run_result[f'{pair_key}_dp_max'] = max(dp_values) if dp_values else 0
                run_result[f'{pair_key}_eo_mean'] = np.mean(eo_values) if eo_values else 0
                run_result[f'{pair_key}_eo_max'] = max(eo_values) if eo_values else 0

        all_results.append(run_result)
    # Calculate and print summary results
    results_df = pd.DataFrame(all_results)
    summary_df = results_df.describe().loc[['mean', 'std']]

    # Print results instead of saving to CSV
    print("\n===== Full Experiment Results =====")
    print(results_df)
    print("\n===== Summary Statistics =====")
    print(summary_df)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MultiFPT method")

    # Experiment settings
    parser.add_argument('--dataset', type=str, default='nba',
                        choices=['nba', 'pokec_z', 'pokec_n', 'credit', 'bail'],
                        help='Name of the dataset')
    parser.add_argument('--model', type=str, default='MultiFPT', help='Model Name')
    # 'FPrompt' requires setting prompt_A=single_sa_sample, fixed_prompt_X_type=mean
    # 'MFairPrompt' requires setting prompt_A=multi_sa_dist, fixed_prompt_X_type=distance
    parser.add_argument('--runs', type=int, default=5, help='Number of repeated experiments')
    parser.add_argument('--seed', type=int, default=42, help='Initial random seed')
    parser.add_argument('--device', type=str, default='cuda', help='Computation device (cuda or cpu)')
    parser.add_argument('--results_dir', type=str, default='results', help='Directory for results (not used for CSV)')
    parser.add_argument('--emb_dir', type=str, default='embedding', help='Directory for embeddings')
    parser.add_argument('--model_dir', type=str, default='trained_model', help='Directory for saved models')
    parser.add_argument('--only_train', action='store_true', default=False, help='Only rewire training set')
    parser.add_argument('--use_sigmoid_prob', action='store_true', default=True,
                        help='Use sigmoid for edge rewire probability')
    # Pre-trained GNN settings
    parser.add_argument('--pretrained_gnn', type=str,
                        default='gcn',
                        choices=['gcn', 'gat', 'gin', 'sage', 'jk'],
                        help='Type of pre-trained GNN')
    parser.add_argument('--pretrain_method', type=str,
                        default='infomax',
                        choices=['infomax'],
                        help='Pre-training method')
    parser.add_argument('--hidden_dim', type=int, default=24, help='Dimension of GNN hidden layers')
    parser.add_argument('--num_layers', type=int, default=2, help='Number of GNN layers')

    # Trainable component settings
    parser.add_argument('--prompt_type', type=str,
                        default='GPF+',
                        choices=['GPF', 'GPF+'],
                        help='Type of prompt')
    parser.add_argument('--num_prompts', type=int, default=1, help='Number of prompts')
    parser.add_argument('--adapter_reduction', type=int, default=4, help='Adapter reduction factor')

    # Training parameters
    parser.add_argument('--lr', type=float, default=0.005, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay')
    parser.add_argument('--epochs', type=int, default=1000, help='Number of training epochs')

    # Early stopping parameters
    parser.add_argument('--early_stop_patience', type=int, default=30, help='Number of consecutive descent epochs')
    parser.add_argument('--early_stop_min_delta', type=float, default=0.02, help='Control accuracy descent幅度')

    parser.add_argument('--lambda_1', type=float, default=1, help='Coefficient for loss_aug')
    parser.add_argument('--lambda_2', type=float, default=1e-5, help='Coefficient for loss_norm')
    parser.add_argument('--alpha', type=float, default=5, help='A prompt sigmoid sensitivity coefficient')
    parser.add_argument('--add_ratio', type=float, default=0.5, help='Edge addition ratio for A prompt')
    parser.add_argument('--remove_ratio', type=float, default=0.5, help='Edge removal ratio for A prompt')

    parser.add_argument('--lambda_mix_ori', type=float, default=0.8,
                        help='Fixed prompt mixing coefficient (proportion of original features)')

    # HSIC settings
    parser.add_argument('--hsic_compute', type=str,
                        default='gaussian_union',
                        choices=['gaussian_ind', 'gaussian_union', 'linear_ind', 'linear_union', 'gaussian_mix_union',
                                 'gaussian_mix_ind'],
                        help='HSIC computation method')
    parser.add_argument('--lambda_fair', type=float, default=1,
                        help='Total weight parameter for GNN_HSIC fairness loss')

    # Settings for cross-sensitive attributes to evaluate
    parser.add_argument('--sens_a', default=[0], nargs='+', type=int, help='List of indices for sensitive attribute A')
    parser.add_argument('--sens_b', default=[0], nargs='+', type=int, help='List of indices for sensitive attribute B')

    args = parser.parse_args()
    main(args)