import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GINConv, GATConv, SAGEConv
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from utils import fixed_prompt,hsic_gaussian,hsic_linear,hsic_mix
from ..metrics.metrics import compute_all_metrics
import time


# 早停机制类
class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.01, restore_best_weights=True):
        """
        Args:
            patience: 容忍验证准确率下降的轮数
            min_delta: 允许的最小准确率下降值（保证acc不下降太多）
            restore_best_weights: 是否恢复最佳状态的权重
        """
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights

        self.best_score = None
        self.counter = 0
        self.early_stop = False
        self.best_weights = None

    def __call__(self, val_acc, model):
        # 初始化最佳分数
        if self.best_score is None:
            self.best_score = val_acc
            self.best_weights = self._get_model_weights(model)
        # 准确率下降超过阈值
        elif val_acc < self.best_score - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        # 准确率提升或下降在允许范围内
        else:
            if val_acc > self.best_score:
                self.best_score = val_acc
                self.best_weights = self._get_model_weights(model)
            self.counter = 0  # 重置计数器

        # 触发早停时恢复最佳权重
        if self.early_stop and self.restore_best_weights:
            self._restore_model_weights(model, self.best_weights)

    def _get_model_weights(self, model):
        """保存可训练组件的权重"""
        return {
            'prompt': model.prompt.state_dict(),
            'adapter': model.adapter.state_dict(),
            'classifier': model.classifier.state_dict()
        }

    def _restore_model_weights(self, model, weights):
        """恢复最佳权重"""
        model.prompt.load_state_dict(weights['prompt'])
        model.adapter.load_state_dict(weights['adapter'])
        model.classifier.load_state_dict(weights['classifier'])


class PreTrainedGNN(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_layers,model_type='gcn'):
        super().__init__()
        self.gnns = torch.nn.ModuleList()
        self.activations = torch.nn.ModuleList()
        # 根据不同模型类型初始化第一层
        if model_type == 'gcn':
            self.gnns.append(GCNConv(in_channels, hidden_channels))
        elif model_type == 'gin':
            # GIN需要MLP作为内部操作
            mlp = nn.Sequential(
                nn.Linear(in_channels, hidden_channels),
                nn.BatchNorm1d(hidden_channels),
                nn.ReLU(),
                nn.Linear(hidden_channels, hidden_channels)
            )
            self.gnns.append(GINConv(mlp))
        elif model_type == 'gat':
            # GAT使用多头注意力，这里使用4个头
            self.gnns.append(GATConv(in_channels, hidden_channels // 4, heads=4))
        elif model_type == 'graphsage':
            self.gnns.append(SAGEConv(in_channels, hidden_channels))
        else:
            raise ValueError(f"不支持的模型类型: {model_type}")

        self.activations.append(nn.LeakyReLU())

        # 添加中间层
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

        # 添加最后一层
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
    """适配器模块，用于微调预训练GNN的输出"""
    def __init__(self, in_channels, reduction_factor=4):
        super(Adapter, self).__init__()
        self.down_proj = nn.Linear(in_channels, in_channels // reduction_factor)
        self.activation = nn.LeakyReLU()
        self.up_proj = nn.Linear(in_channels // reduction_factor, in_channels)
        self.norm = nn.BatchNorm1d(in_channels, affine=False)  # 不学习的批归一化

        # 初始化参数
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
        return residual + x  # 残差连接，确保适配器初始时接近恒等变换
        # 加残差连接效果更好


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
    """提示模块，用于修改输入特征"""

    def __init__(self, in_channels, num_prompts=1):
        super(Prompt, self).__init__()
        # 可学习的提示参数
        self.prompts = nn.Parameter(torch.randn(1, in_channels))
        self.num_prompts = num_prompts

        # 初始化参数
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.prompts)

    def forward(self, x):
        # 拼接原始节点特征和提示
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
        # weight = torch.exp(score) / torch.sum(torch.exp(score), dim=1).view(-1, 1)
        weight = F.softmax(score, dim=1)
        p = weight.mm(self.p_list)

        return x + p

class MultiFPT(nn.Module):
    def __init__(
            self, args, pretrained_gnn, in_channels, hidden_dim
            # num_prompts=10, adapter_reduction=4,
            # lr=0.001, weight_decay=1e-5, epochs=2000
    ):
        super(MultiFPT, self).__init__()

        # 固定预训练GNN参数
        self.gnn = pretrained_gnn
        for param in self.gnn.parameters():
            param.requires_grad = False  # 冻结GNN参数
        self.gnn.eval()  # 设置为评估模式

        # 可训练组件
        if args.prompt_type=='GPF+':
            self.prompt = Prompt_plus(in_channels, args.num_prompts)
        else:
            self.prompt = Prompt(in_channels, args.num_prompts) #num_prompts在内部固定为1，不受外部参数影响
        self.adapter = Adapter(hidden_dim, args.adapter_reduction)
        self.classifier = Classifier(hidden_dim)

        # 优化器只包含可训练参数（adapter、prompt、classifier）
        self.optimizer = torch.optim.Adam(
            list(self.prompt.parameters()) +
            list(self.adapter.parameters()) +
            list(self.classifier.parameters()),
            lr=args.lr,
            weight_decay=args.weight_decay
        )

        # 损失函数
        self.criterion = nn.BCEWithLogitsLoss()

        # 超参数
        self.args = args
        self.device = None
        self.best_val_acc = 0
        self.best_model_params = None

        # 早停机制参数（从args中获取或使用默认值）
        self.early_stopping = EarlyStopping(
            patience=args.early_stop_patience,
            min_delta=args.early_stop_min_delta,  # 控制acc下降幅度
            restore_best_weights=True
        )

    def forward(self, x, edge_index, idx_train, sens,sens_list):
        aug_x = fixed_prompt(x, idx_train, sens_list,lambda_val=self.args.lambda_mix_ori)
        aug_x_with_prompt = self.prompt(aug_x)  # (n_nodes + num_prompts, in_channels)
        x_with_prompt = self.prompt(x)
        # 2. 预训练GNN前向传播（不计算梯度）
        with torch.no_grad():
            gnn_out = self.gnn(x_with_prompt, edge_index)  # (n_nodes + num_prompts, hidden_dim)
            gnn_out_aug = self.gnn(aug_x_with_prompt, edge_index)  # (n_nodes + num_prompts, hidden_dim)

        # 3. 应用适配器
        adapter_out = self.adapter(gnn_out)  # (n_nodes , hidden_dim) (67796,24)
        adapter_out_aug = self.adapter(gnn_out_aug)  # (n_nodes , hidden_dim)

        # 4. 分类（只关心原始节点的预测）
        n_nodes = x.shape[0]
        logits = self.classifier(adapter_out[:n_nodes])  # (n_nodes, 1)
        logits_aug = self.classifier(adapter_out_aug[:n_nodes])  # (n_nodes, 1)

        return logits, adapter_out[:n_nodes],logits_aug, x_with_prompt # 返回原始节点的预测和嵌入

    def train_step(self, x, edge_index, labels, idx_train, sens,sens_list):
        self.train()
        self.optimizer.zero_grad()

        logits, z,logits_aug ,x_with_prompt= self.forward(x, edge_index, idx_train, sens,sens_list) # z:(67796,24)
        loss_cl = self.criterion(logits[idx_train], labels[idx_train].unsqueeze(1).float())
        loss_aug = self.criterion(logits_aug[idx_train], labels[idx_train].unsqueeze(1).float())
        loss_norm = torch.norm(logits - logits_aug)
        # 计算多属性HSIC损失
        fair_loss_zs=0
        fair_loss_zy=0
        fair_loss_xs=0
        sens_list_stack = torch.stack(sens_list, dim=0).t()
        if self.args.hsic_compute == 'gaussian_ind':
            for j in range(len(sens_list)):  # 遍历每个敏感属性
                fair_loss_zs += hsic_gaussian(z[idx_train], sens_list[j][idx_train])
                fair_loss_xs += hsic_gaussian(x_with_prompt[idx_train], sens_list[j][idx_train])
        elif self.args.hsic_compute == 'gaussian_union':  # 所有敏感属性联合起来计算
            # sens_list_stack = torch.stack(sens_list, dim=0).t()
            fair_loss_zs += hsic_gaussian(z[idx_train], sens_list_stack[idx_train])
            fair_loss_xs += hsic_gaussian(x_with_prompt[idx_train], sens_list_stack[idx_train])
        elif self.args.hsic_compute == 'gaussian_mix_union':
            fair_loss_zs += hsic_mix(z[idx_train], sens_list_stack[idx_train])
            fair_loss_xs += hsic_mix(x_with_prompt[idx_train], sens_list_stack[idx_train])
        elif self.args.hsic_compute == 'gaussian_mix_ind':
            for j in range(len(sens_list)):  # 遍历每个敏感属性
                fair_loss_zs += hsic_mix(z[idx_train], sens_list[j][idx_train])
                fair_loss_xs += hsic_mix(x_with_prompt[idx_train], sens_list[j][idx_train])
        fair_loss_zy += hsic_gaussian(z[idx_train], labels.float()[idx_train])

        loss = (loss_cl + self.args.lambda_1 * (loss_aug + self.args.lambda_2 * loss_norm) +
                self.args.lambda_fair * (fair_loss_zs+fair_loss_xs-fair_loss_zy))
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def evaluate(self, x, edge_index, labels, idx, sens,sens_list):
        self.eval()
        with torch.no_grad():
            logits, emb,_,_ = self.forward(x, edge_index, idx, sens,sens_list)
            logits = logits[idx].squeeze()
            labels = labels[idx]

            # 计算准确率
            preds = (logits > 0).type_as(labels)
            acc = accuracy_score(labels.cpu(), preds.cpu())

            # 计算AUC
            try:
                auc = roc_auc_score(labels.cpu(), logits.cpu())
            except:
                auc = 0.0

            # 计算公平性指标
            parity, equality = self.fair_metric(preds, labels, sens, idx)


            return acc, auc, parity, equality, emb,preds

    def fair_metric(self, preds, labels, sens, idx):
        """计算统计均等和机会均等"""
        sens = sens[idx].cpu().numpy()
        labels = labels.cpu().numpy()
        preds = preds.cpu().numpy()

        # 统计均等 (Statistical Parity)
        s0_mask = sens == 0
        s1_mask = sens == 1
        parity = abs(np.mean(preds[s0_mask]) - np.mean(preds[s1_mask]))

        # 机会均等 (Equal Opportunity)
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

    def fit(self, x, edge_index, labels, sens, sens_list,idx_train, idx_val, device="cuda",epoch_times=None):
        self = self.to(device)
        self.device = device

        x = x.to(device)

        edge_index = edge_index.to(device)
        labels = labels.to(device)
        sens = sens.to(device)
        idx_train = idx_train.to(device)
        idx_val = idx_val.to(device)

        # 初始化epoch_times列表（如果未提供）
        if epoch_times is None:
            epoch_times = []

        # 初始化早停机制
        self.early_stopping = EarlyStopping(
            patience=getattr(self.args, 'early_stop_patience', 10),
            min_delta=getattr(self.args, 'early_stop_min_delta', 0.001)  # 确保acc下降不超过此值
        )

        # 训练循环
        for epoch in range(self.args.epochs):
            epoch_start_time = time.time()  # 记录epoch开始时间
            # 训练步骤
            train_loss = self.train_step(x, edge_index, labels, idx_train, sens,sens_list)

            epoch_end_time = time.time()  # 记录epoch结束时间
            epoch_duration = epoch_end_time - epoch_start_time
            epoch_times.append(epoch_duration)  # 记录epoch时间

            # 每10个epoch记录一次详细指标
            if (epoch + 1) % 10 == 0:
                # 验证步骤
                val_acc, val_auc, val_parity, val_equality, _,_ = self.evaluate(
                    x, edge_index, labels, idx_val, sens,sens_list
                )

                # 检查早停条件
                self.early_stopping(val_acc, self)
                if self.early_stopping.early_stop:
                    print(f"Early Stopping at Epoch {epoch + 1}, best val acc: {self.early_stopping.best_score:.4f}")
                    break

            # 每100轮打印一次
            if (epoch + 1) % 100 == 0:
                print(f"Epoch {epoch + 1}/{self.args.epochs}")
                print(f"Train Loss: {train_loss:.4f} | Val Acc: {val_acc:.4f} | Val Parity: {val_parity:.4f}")

        # 恢复最佳模型参数
        self.early_stopping._restore_model_weights(self, self.early_stopping.best_weights)
        return self, epoch_times

    def test(self, x, edge_index, labels, sens,sens_list, idx_test):
        self.eval()
        x = x.to(self.device)
        edge_index = edge_index.to(self.device)
        labels = labels.to(self.device)
        # sens = sens.to(self.device)
        idx_test = idx_test.to(self.device)

        # 1. 应用提示（扩展节点集）
        x_with_prompt = self.prompt(x)
        with torch.no_grad():
            gnn_out = self.gnn(x_with_prompt, edge_index)
            emb = self.adapter(gnn_out)
            logits = self.classifier(emb)

        # 计算所有指标
        metrics = compute_all_metrics(
            logits=logits,
            labels=labels,
            sens_list=sens_list,
            idx_test=idx_test,
            sens_pairs=zip(self.args.sens_a, self.args.sens_b) if hasattr(self.args, 'sens_a') else None
        )

        # 添加嵌入向量到结果中
        metrics['embeddings'] = emb.cpu().numpy()

        return metrics

