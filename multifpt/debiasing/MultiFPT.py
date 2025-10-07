import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GINConv, GATConv, SAGEConv
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from utils import fixed_prompt, hsic_gaussian, hsic_linear, hsic_mix
from ..metrics.metrics import compute_all_metrics
import time


# Early stopping mechanism class
class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.01, restore_best_weights=True):
        """
        Args:
            patience: Number of epochs to wait for validation accuracy improvement
            min_delta: Minimum allowed accuracy drop (ensures accuracy doesn't drop too much)
            restore_best_weights: Whether to restore weights from the best state
        """
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights

        self.best_score = None
        self.counter = 0
        self.early_stop = False
        self.best_weights = None

    def __call__(self, val_acc, model):
        # Initialize best score
        if self.best_score is None:
            self.best_score = val_acc
            self.best_weights = self._get_model_weights(model)
        # Accuracy drops below threshold
        elif val_acc < self.best_score - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        # Accuracy improves or drops within allowed range
        else:
            if val_acc > self.best_score:
                self.best_score = val_acc
                self.best_weights = self._get_model_weights(model)
            self.counter = 0  # Reset counter

        # Restore best weights when early stopping is triggered
        if self.early_stop and self.restore_best_weights:
            self._restore_model_weights(model, self.best_weights)

    def _get_model_weights(self, model):
        """Save weights of trainable components"""
        return {
            'prompt': model.prompt.state_dict(),
            'adapter': model.adapter.state_dict(),
            'classifier': model.classifier.state_dict()
        }

    def _restore_model_weights(self, model, weights):
        """Restore best weights"""
        model.prompt.load_state_dict(weights['prompt'])
        model.adapter.load_state_dict(weights['adapter'])
        model.classifier.load_state_dict(weights['classifier'])


class PreTrainedGNN(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_layers, model_type='gcn'):
        super().__init__()
        self.gnns = torch.nn.ModuleList()
        self.activations = torch.nn.ModuleList()

        # Initialize first layer based on model type
        if model_type == 'gcn':
            self.gnns.append(GCNConv(in_channels, hidden_channels))
        elif model_type == 'gin':
            # GIN requires MLP as internal operation
            mlp = nn.Sequential(
                nn.Linear(in_channels, hidden_channels),
                nn.BatchNorm1d(hidden_channels),
                nn.ReLU(),
                nn.Linear(hidden_channels, hidden_channels)
            )
            self.gnns.append(GINConv(mlp))
        elif model_type == 'gat':
            # GAT uses multi-head attention, here using 4 heads
            self.gnns.append(GATConv(in_channels, hidden_channels // 4, heads=4))
        elif model_type == 'graphsage':
            self.gnns.append(SAGEConv(in_channels, hidden_channels))
        else:
            raise ValueError(f"Unsupported model type: {model_type}")

        self.activations.append(nn.LeakyReLU())

        # Add intermediate layers
        for _ in range(num_layers - 2):
            if model_type == 'gcn':
                self.gnns.append(GCNConv(hidden_channels, hidden_channels))
            elif model_type == 'gin':
                mlp = nn.Sequential(
                    nn.Linear(hidden_channels, hidden_channels),
                    nn.BatchNorm1d(hidden_channels),
                    nn.ReLU(),
                    nn.Linear(hidden_channels, hidden_channels)
                )
                self.gnns.append(GINConv(mlp))
            elif model_type == 'gat':
                self.gnns.append(GATConv(hidden_channels, hidden_channels // 4, heads=4))
            elif model_type == 'graphsage':
                self.gnns.append(SAGEConv(hidden_channels, hidden_channels))

        # Add final layer
        if model_type == 'gcn':
            self.gnns.append(GCNConv(hidden_channels, hidden_channels))
        elif model_type == 'gin':
            mlp = nn.Sequential(
                nn.Linear(hidden_channels, hidden_channels),
                nn.BatchNorm1d(hidden_channels),
                nn.ReLU(),
                nn.Linear(hidden_channels, hidden_channels)
            )
            self.gnns.append(GINConv(mlp))
        elif model_type == 'gat':
            self.gnns.append(GATConv(hidden_channels, hidden_channels // 4, heads=4))
        elif model_type == 'graphsage':
            self.gnns.append(SAGEConv(hidden_channels, hidden_channels))

        self.activations.append(nn.LeakyReLU())

        for m in self.modules():
            self.weights_init(m)

    def weights_init(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight.data)
            if m.bias is not None:
                m.bias.data.fill_(0.0)

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.gnns[:-1]):
            x = conv(x, edge_index)
            x = self.activations[i](x)
        x = self.gnns[-1](x, edge_index)
        x = self.activations[-1](x)
        return x


class Adapter(nn.Module):
    """Adapter module for fine-tuning pre-trained GNN outputs"""

    def __init__(self, in_channels, reduction_factor=4):
        super(Adapter, self).__init__()
        self.down_proj = nn.Linear(in_channels, in_channels // reduction_factor)
        self.activation = nn.LeakyReLU()
        self.up_proj = nn.Linear(in_channels // reduction_factor, in_channels)
        self.norm = nn.BatchNorm1d(in_channels, affine=False)  # Non-learnable batch normalization

        # Initialize parameters
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.down_proj.weight)
        nn.init.zeros_(self.down_proj.bias)
        nn.init.xavier_uniform_(self.up_proj.weight)
        nn.init.zeros_(self.up_proj.bias)

    def forward(self, x):
        residual = x
        x = self.down_proj(x)
        x = self.activation(x)
        x = self.up_proj(x)
        x = self.norm(x)
        return residual + x  # Residual connection ensures adapter initially approximates identity transformation


class Classifier(nn.Module):
    def __init__(self, in_channels):
        super(Classifier, self).__init__()
        self.cla = nn.Linear(in_channels, 1)
        for m in self.modules():
            self.weights_init(m)

    def weights_init(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight.data)
            if m.bias is not None:
                m.bias.data.fill_(0.0)

    def forward(self, x):
        return self.cla(x)


class Prompt(nn.Module):
    """Prompt module for modifying input features"""

    def __init__(self, in_channels, num_prompts=1):
        super(Prompt, self).__init__()
        # Learnable prompt parameters
        self.prompts = nn.Parameter(torch.randn(1, in_channels))
        self.num_prompts = num_prompts

        # Initialize parameters
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.prompts)

    def forward(self, x):
        # Concatenate original node features and prompts
        # return torch.cat([x, self.prompts], dim=0)
        return x + self.prompts


class Prompt_plus(nn.Module):
    def __init__(self, in_channels: int, p_num: int):
        super(Prompt_plus, self).__init__()
        self.p_list = nn.Parameter(torch.Tensor(p_num, in_channels))
        self.a = nn.Linear(in_channels, p_num)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.p_list)
        self.a.reset_parameters()

    def forward(self, x: torch.Tensor):
        score = self.a(x)
        weight = F.softmax(score, dim=1)
        p = weight.mm(self.p_list)

        return x + p


class MultiFPT(nn.Module):
    def __init__(
            self, args, pretrained_gnn, in_channels, hidden_dim
    ):
        super(MultiFPT, self).__init__()

        # Freeze pre-trained GNN parameters
        self.gnn = pretrained_gnn
        for param in self.gnn.parameters():
            param.requires_grad = False  # Freeze GNN parameters
        self.gnn.eval()  # Set to evaluation mode

        # Trainable components
        if args.prompt_type == 'GPF+':
            self.prompt = Prompt_plus(in_channels, args.num_prompts)
        else:
            self.prompt = Prompt(in_channels, args.num_prompts)  # num_prompts fixed to 1 internally
        self.adapter = Adapter(hidden_dim, args.adapter_reduction)
        self.classifier = Classifier(hidden_dim)

        # Optimizer only includes trainable parameters (adapter, prompt, classifier)
        self.optimizer = torch.optim.Adam(
            list(self.prompt.parameters()) +
            list(self.adapter.parameters()) +
            list(self.classifier.parameters()),
            lr=args.lr,
            weight_decay=args.weight_decay
        )

        # Loss function
        self.criterion = nn.BCEWithLogitsLoss()

        # Hyperparameters
        self.args = args
        self.device = None
        self.best_val_acc = 0
        self.best_model_params = None

        # Early stopping parameters (from args or use defaults)
        self.early_stopping = EarlyStopping(
            patience=args.early_stop_patience,
            min_delta=args.early_stop_min_delta,  # Control accuracy drop range
            restore_best_weights=True
        )

    def forward(self, x, edge_index, idx_train, sens, sens_list):
        aug_x = fixed_prompt(x, idx_train, sens_list, lambda_val=self.args.lambda_mix_ori)
        aug_x_with_prompt = self.prompt(aug_x)  # (n_nodes + num_prompts, in_channels)
        x_with_prompt = self.prompt(x)

        # Pre-trained GNN forward pass (no gradient computation)
        with torch.no_grad():
            gnn_out = self.gnn(x_with_prompt, edge_index)  # (n_nodes + num_prompts, hidden_dim)
            gnn_out_aug = self.gnn(aug_x_with_prompt, edge_index)  # (n_nodes + num_prompts, hidden_dim)

        # Apply adapter
        adapter_out = self.adapter(gnn_out)  # (n_nodes, hidden_dim)
        adapter_out_aug = self.adapter(gnn_out_aug)  # (n_nodes, hidden_dim)

        # Classification (only care about original node predictions)
        n_nodes = x.shape[0]
        logits = self.classifier(adapter_out[:n_nodes])  # (n_nodes, 1)
        logits_aug = self.classifier(adapter_out_aug[:n_nodes])  # (n_nodes, 1)

        return logits, adapter_out[
                       :n_nodes], logits_aug, x_with_prompt  # Return original node predictions and embeddings

    def train_step(self, x, edge_index, labels, idx_train, sens, sens_list):
        self.train()
        self.optimizer.zero_grad()

        logits, z, logits_aug, x_with_prompt = self.forward(x, edge_index, idx_train, sens, sens_list)
        loss_cl = self.criterion(logits[idx_train], labels[idx_train].unsqueeze(1).float())
        loss_aug = self.criterion(logits_aug[idx_train], labels[idx_train].unsqueeze(1).float())
        loss_norm = torch.norm(logits - logits_aug)

        # Calculate multi-attribute HSIC loss
        fair_loss_zs = 0
        fair_loss_zy = 0
        fair_loss_xs = 0
        sens_list_stack = torch.stack(sens_list, dim=0).t()

        if self.args.hsic_compute == 'gaussian_ind':
            for j in range(len(sens_list)):  # Iterate through each sensitive attribute
                fair_loss_zs += hsic_gaussian(z[idx_train], sens_list[j][idx_train])
                fair_loss_xs += hsic_gaussian(x_with_prompt[idx_train], sens_list[j][idx_train])
        elif self.args.hsic_compute == 'gaussian_union':  # Calculate with all sensitive attributes combined
            fair_loss_zs += hsic_gaussian(z[idx_train], sens_list_stack[idx_train])
            fair_loss_xs += hsic_gaussian(x_with_prompt[idx_train], sens_list_stack[idx_train])
        elif self.args.hsic_compute == 'gaussian_mix_union':
            fair_loss_zs += hsic_mix(z[idx_train], sens_list_stack[idx_train])
            fair_loss_xs += hsic_mix(x_with_prompt[idx_train], sens_list_stack[idx_train])
        elif self.args.hsic_compute == 'gaussian_mix_ind':
            for j in range(len(sens_list)):  # Iterate through each sensitive attribute
                fair_loss_zs += hsic_mix(z[idx_train], sens_list[j][idx_train])
                fair_loss_xs += hsic_mix(x_with_prompt[idx_train], sens_list[j][idx_train])

        fair_loss_zy += hsic_gaussian(z[idx_train], labels.float()[idx_train])

        loss = (loss_cl + self.args.lambda_1 * (loss_aug + self.args.lambda_2 * loss_norm) +
                self.args.lambda_fair * (fair_loss_zs + fair_loss_xs - fair_loss_zy))
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def evaluate(self, x, edge_index, labels, idx, sens, sens_list):
        self.eval()
        with torch.no_grad():
            logits, emb, _, _ = self.forward(x, edge_index, idx, sens, sens_list)
            logits = logits[idx].squeeze()
            labels = labels[idx]

            # Calculate accuracy
            preds = (logits > 0).type_as(labels)
            acc = accuracy_score(labels.cpu(), preds.cpu())

            # Calculate AUC
            try:
                auc = roc_auc_score(labels.cpu(), logits.cpu())
            except:
                auc = 0.0

            # Calculate fairness metrics
            parity, equality = self.fair_metric(preds, labels, sens, idx)

            return acc, auc, parity, equality, emb, preds

    def fair_metric(self, preds, labels, sens, idx):
        """Calculate statistical parity and equal opportunity"""
        sens = sens[idx].cpu().numpy()
        labels = labels.cpu().numpy()
        preds = preds.cpu().numpy()

        # Statistical Parity
        s0_mask = sens == 0
        s1_mask = sens == 1
        parity = abs(np.mean(preds[s0_mask]) - np.mean(preds[s1_mask]))

        # Equal Opportunity
        y1_mask = labels == 1
        s0_y1_mask = s0_mask & y1_mask
        s1_y1_mask = s1_mask & y1_mask

        if np.sum(s0_y1_mask) == 0 or np.sum(s1_y1_mask) == 0:
            equality = 0.0
        else:
            equality = abs(
                np.mean(preds[s0_y1_mask]) - np.mean(preds[s1_y1_mask])
            )

        return parity, equality

    def fit(self, x, edge_index, labels, sens, sens_list, idx_train, idx_val, device="cuda", epoch_times=None):
        self = self.to(device)
        self.device = device

        x = x.to(device)
        edge_index = edge_index.to(device)
        labels = labels.to(device)
        sens = sens.to(device)
        idx_train = idx_train.to(device)
        idx_val = idx_val.to(device)

        # Initialize epoch_times list (if not provided)
        if epoch_times is None:
            epoch_times = []

        # Initialize early stopping mechanism
        self.early_stopping = EarlyStopping(
            patience=getattr(self.args, 'early_stop_patience', 10),
            min_delta=getattr(self.args, 'early_stop_min_delta', 0.001)
            # Ensure accuracy doesn't drop beyond this value
        )

        # Training loop
        for epoch in range(self.args.epochs):
            epoch_start_time = time.time()  # Record epoch start time
            # Training step
            train_loss = self.train_step(x, edge_index, labels, idx_train, sens, sens_list)

            epoch_end_time = time.time()  # Record epoch end time
            epoch_duration = epoch_end_time - epoch_start_time
            epoch_times.append(epoch_duration)  # Record epoch time

            # Log detailed metrics every 10 epochs
            if (epoch + 1) % 10 == 0:
                # Validation step
                val_acc, val_auc, val_parity, val_equality, _, _ = self.evaluate(
                    x, edge_index, labels, idx_val, sens, sens_list
                )

                # Check early stopping condition
                self.early_stopping(val_acc, self)
                if self.early_stopping.early_stop:
                    print(f"Early Stopping at Epoch {epoch + 1}, best val acc: {self.early_stopping.best_score:.4f}")
                    break

            # Print every 100 epochs
            if (epoch + 1) % 100 == 0:
                print(f"Epoch {epoch + 1}/{self.args.epochs}")
                print(f"Train Loss: {train_loss:.4f} | Val Acc: {val_acc:.4f} | Val Parity: {val_parity:.4f}")

        # Restore best model parameters
        self.early_stopping._restore_model_weights(self, self.early_stopping.best_weights)
        return self, epoch_times

    def test(self, x, edge_index, labels, sens, sens_list, idx_test):
        self.eval()
        x = x.to(self.device)
        edge_index = edge_index.to(self.device)
        labels = labels.to(self.device)
        idx_test = idx_test.to(self.device)

        # Apply prompt (extend node set)
        x_with_prompt = self.prompt(x)
        with torch.no_grad():
            gnn_out = self.gnn(x_with_prompt, edge_index)
            emb = self.adapter(gnn_out)
            logits = self.classifier(emb)

        # Calculate all metrics
        metrics = compute_all_metrics(
            logits=logits,
            labels=labels,
            sens_list=sens_list,
            idx_test=idx_test,
            sens_pairs=zip(self.args.sens_a, self.args.sens_b) if hasattr(self.args, 'sens_a') else None
        )

        # Add embedding vectors to results
        metrics['embeddings'] = emb.cpu().numpy()

        return metrics