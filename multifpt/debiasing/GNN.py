import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    GCNConv,
    GATConv,
    GINConv,
    SAGEConv,
    DeepGraphInfomax,
    JumpingKnowledge,
)
import os
from sklearn.metrics import accuracy_score, roc_auc_score, recall_score, f1_score

from sklearn.metrics import accuracy_score, roc_auc_score, recall_score, f1_score
from torch.nn.utils import spectral_norm
from torch_geometric.utils import dropout_adj, convert

import torch.nn.functional as F
import torch.optim as optim

import time
# import argparse
import numpy as np
import scipy.sparse as sp
from ..metrics.metrics import DTO,compute_all_metrics

class SimpleNN(nn.Module):
    def __init__(self, input_dim):
        super(SimpleNN, self).__init__()
        self.fc = nn.Linear(input_dim, 1)

    def forward(self, x):
        return self.fc(x)


def accuracy(output, labels):
    output = output.squeeze()
    preds = (output > 0).type_as(labels)
    correct = preds.eq(labels).double()
    correct = correct.sum()
    return correct / len(labels)


class Classifier(nn.Module):
    def __init__(self, ft_in, nb_classes):
        super(Classifier, self).__init__()

        # Classifier projector
        self.fc1 = spectral_norm(nn.Linear(ft_in, nb_classes))

    def forward(self, seq):
        ret = self.fc1(seq)
        return ret


# class GCN(nn.Module):
#     def __init__(self, nfeat, nhid, dropout=0.5):
#         super(GCN, self).__init__()
#         self.gc1 = GCNConv(nfeat, nhid)
#
#     def forward(self, x, edge_index):
#         x = self.gc1(x, edge_index)
#         return x


class GCN(nn.Module):
    def __init__(self, nfeat, nhid, num_layers=2, dropout=0.5):
        super(GCN, self).__init__()
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(nfeat, nhid))

        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(nhid, nhid))

        self.dropout = dropout
        self.activation = F.relu

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i != len(self.convs) - 1:  # 最后一层不加激活函数和dropout
                x = self.activation(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class GIN(nn.Module):
    def __init__(self, nfeat, nhid, num_layers=2, dropout=0.5):
        super(GIN, self).__init__()
        self.convs = nn.ModuleList()

        for i in range(num_layers):
            if i == 0:
                input_dim = nfeat
            else:
                input_dim = nhid

            mlp = nn.Sequential(
                spectral_norm(nn.Linear(input_dim, nhid)),
                nn.ReLU(),
                nn.BatchNorm1d(nhid),
                spectral_norm(nn.Linear(nhid, nhid)),
            )
            self.convs.append(GINConv(mlp))

        self.dropout = dropout

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i != len(self.convs) - 1:  # 最后一层不加激活函数和dropout
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class JK(nn.Module):
    def __init__(self, nfeat, nhid, num_layers=2, dropout=0.5):
        super(JK, self).__init__()
        self.convs = nn.ModuleList()
        self.convs.append(spectral_norm(GCNConv(nfeat, nhid)))

        for _ in range(num_layers - 1):
            self.convs.append(spectral_norm(GCNConv(nhid, nhid)))

        self.jk = JumpingKnowledge(mode="max")
        self.transition = nn.Sequential(nn.ReLU())
        self.dropout = dropout

    def forward(self, x, edge_index):
        xs = []
        for conv in self.convs:
            x = conv(x, edge_index)
            x = self.transition(x)
            xs.append(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.jk(xs)
        return x


class SAGE(nn.Module):
    def __init__(self, nfeat, nhid, num_layers=2, dropout=0.5):
        super(SAGE, self).__init__()
        self.convs = nn.ModuleList()

        for i in range(num_layers):
            if i == 0:
                input_dim = nfeat
            else:
                input_dim = nhid

            conv = SAGEConv(input_dim, nhid, normalize=True)
            conv.aggr = "mean"
            self.convs.append(conv)

        self.dropout = dropout
        self.transition = nn.Sequential(
            nn.ReLU(),
            nn.BatchNorm1d(nhid),
            nn.Dropout(p=dropout)
        )

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i != len(self.convs) - 1:  # 最后一层不加transition
                x = self.transition(x)
        return x


class Encoder_DGI(nn.Module):
    def __init__(self, nfeat, nhid):
        super(Encoder_DGI, self).__init__()
        self.hidden_ch = nhid
        self.conv = spectral_norm(GCNConv(nfeat, self.hidden_ch))
        self.activation = nn.PReLU()

    def corruption(self, x, edge_index):
        # corrupted features are obtained by row-wise shuffling of the original features
        # corrupted graph consists of the same nodes but located in different places
        return x[torch.randperm(x.size(0))], edge_index

    def summary(self, z, *args, **kwargs):
        return torch.sigmoid(z.mean(dim=0))

    def forward(self, x, edge_index):
        x = self.conv(x, edge_index)
        x = self.activation(x)
        return x


class GraphInfoMax(nn.Module):
    def __init__(self, enc_dgi):
        super(GraphInfoMax, self).__init__()
        self.dgi_model = DeepGraphInfomax(
            enc_dgi.hidden_ch, enc_dgi, enc_dgi.summary, enc_dgi.corruption
        )

    def forward(self, x, edge_index):
        pos_z, neg_z, summary = self.dgi_model(x, edge_index)
        return pos_z


# class GIN(nn.Module):
#     def __init__(self, nfeat, nhid, dropout=0.5):
#         super(GIN, self).__init__()
#
#         self.mlp1 = nn.Sequential(
#             spectral_norm(nn.Linear(nfeat, nhid)),
#             nn.ReLU(),
#             nn.BatchNorm1d(nhid),
#             spectral_norm(nn.Linear(nhid, nhid)),
#         )
#         self.conv1 = GINConv(self.mlp1)
#
#     def forward(self, x, edge_index):
#         x = self.conv1(x, edge_index)
#         return x
#
#
# class JK(nn.Module):
#     def __init__(self, nfeat, nhid, dropout=0.5):
#         super(JK, self).__init__()
#         self.conv1 = spectral_norm(GCNConv(nfeat, nhid))
#         self.convx = spectral_norm(GCNConv(nhid, nhid))
#         self.jk = JumpingKnowledge(mode="max")
#         self.transition = nn.Sequential(
#             nn.ReLU(),
#         )
#
#         for m in self.modules():
#             self.weights_init(m)
#
#     def weights_init(self, m):
#         if isinstance(m, nn.Linear):
#             torch.nn.init.xavier_uniform_(m.weight.data)
#             if m.bias is not None:
#                 m.bias.data.fill_(0.0)
#
#     def forward(self, x, edge_index):
#         xs = []
#         x = self.conv1(x, edge_index)
#         x = self.transition(x)
#         xs.append(x)
#         for _ in range(1):
#             x = self.convx(x, edge_index)
#             x = self.transition(x)
#             xs.append(x)
#         x = self.jk(xs)
#         return x
#
#
# class SAGE(nn.Module):
#     def __init__(self, nfeat, nhid, dropout=0.5):
#         super(SAGE, self).__init__()
#
#         # Implemented spectral_norm in the sage main file
#         # ~/anaconda3/envs/PYTORCH/lib/python3.7/site-packages/torch_geometric/nn/conv/sage_conv.py
#         self.conv1 = SAGEConv(nfeat, nhid, normalize=True)
#         self.conv1.aggr = "mean"
#         self.transition = nn.Sequential(
#             nn.ReLU(), nn.BatchNorm1d(nhid), nn.Dropout(p=dropout)
#         )
#         self.conv2 = SAGEConv(nhid, nhid, normalize=True)
#         self.conv2.aggr = "mean"
#
#         for m in self.modules():
#             self.weights_init(m)
#
#     def weights_init(self, m):
#         if isinstance(m, nn.Linear):
#             torch.nn.init.xavier_uniform_(m.weight.data)
#             if m.bias is not None:
#                 m.bias.data.fill_(0.0)
#
#     def forward(self, x, edge_index):
#         x = self.conv1(x, edge_index)
#         x = self.transition(x)
#         x = self.conv2(x, edge_index)
#         return x
#
#
# class Encoder_DGI(nn.Module):
#     def __init__(self, nfeat, nhid):
#         super(Encoder_DGI, self).__init__()
#         self.hidden_ch = nhid
#         self.conv = spectral_norm(GCNConv(nfeat, self.hidden_ch))
#         self.activation = nn.PReLU()
#
#     def corruption(self, x, edge_index):
#         # corrupted features are obtained by row-wise shuffling of the original features
#         # corrupted graph consists of the same nodes but located in different places
#         return x[torch.randperm(x.size(0))], edge_index
#
#     def summary(self, z, *args, **kwargs):
#         return torch.sigmoid(z.mean(dim=0))
#
#     def forward(self, x, edge_index):
#         x = self.conv(x, edge_index)
#         x = self.activation(x)
#         return x
#
#
# class GraphInfoMax(nn.Module):
#     def __init__(self, enc_dgi):
#         super(GraphInfoMax, self).__init__()
#         self.dgi_model = DeepGraphInfomax(
#             enc_dgi.hidden_ch, enc_dgi, enc_dgi.summary, enc_dgi.corruption
#         )
#
#     def forward(self, x, edge_index):
#         pos_z, neg_z, summary = self.dgi_model(x, edge_index)
#         return pos_z


class Encoder(torch.nn.Module):
    def __init__(
            self, in_channels: int,
            out_channels: int,
            base_model="gcn", #k: int = 2
            num_layers = 2,  # 添加层数参数
            dropout = 0.5
    ):
        super(Encoder, self).__init__()
        self.base_model = base_model
        self.num_layers = num_layers
        if self.base_model == "gcn":
            self.conv = GCN(in_channels, out_channels, num_layers, dropout)
        elif self.base_model == "gin":
            self.conv = GIN(in_channels, out_channels, num_layers, dropout)
        elif self.base_model == "sage":
            self.conv = SAGE(in_channels, out_channels, num_layers, dropout)
        elif self.base_model == "infomax":
            enc_dgi = Encoder_DGI(nfeat=in_channels, nhid=out_channels)
            self.conv = GraphInfoMax(enc_dgi=enc_dgi)
        elif self.base_model == "jk":
            self.conv = JK(in_channels, out_channels, num_layers, dropout)

        for m in self.modules():
            self.weights_init(m)

    def weights_init(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight.data)
            if m.bias is not None:
                m.bias.data.fill_(0.0)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor):
        x = self.conv(x, edge_index)
        return x


class GNN(torch.nn.Module):
    def __init__(
            self,
            args,
            adj,
            features,
            labels,
            idx_train,
            idx_val,
            idx_test,
            sens,
            sens_idx,
            num_hidden=16,
            num_proj_hidden=16,
            num_layers=2,  # 添加层数参数
            dropout=0.5,
            lr=0.001,
            weight_decay=1e-5,
            # drop_edge_rate_1=0.1,
            # drop_edge_rate_2=0.1,
            # drop_feature_rate_1=0.1,
            # drop_feature_rate_2=0.1,
            encoder="gcn",
            sim_coeff=0.5,
            nclass=1,
            device="cuda",

    ):
        super(GNN, self).__init__()
        self.args=args
        self.device = device

        # self.edge_index = convert.from_scipy_sparse_matrix(sp.coo_matrix(adj.to_dense().numpy()))[0]
        self.edge_index = adj.coalesce().indices()
        self.encoder_name=encoder
        self.encoder = Encoder(
            in_channels=features.shape[1],
            out_channels=num_hidden,
            base_model=encoder,
            num_layers=num_layers,  # 传递层数参数
            dropout=dropout
        ).to(device)
        # multifpt = SSF(encoder=encoder, num_hidden=args.hidden, num_proj_hidden=args.proj_hidden, sim_coeff=args.sim_coeff,
        # nclass=num_class).to(device)

        self.sim_coeff = sim_coeff
        # self.encoder = encoder
        self.labels = labels

        self.idx_train = idx_train
        self.idx_val = idx_val
        self.idx_test = idx_test
        self.sens_list = sens
        self.sens_idx = sens_idx
        # self.drop_edge_rate_1 = self.drop_edge_rate_2 = 0
        # self.drop_feature_rate_1 = self.drop_feature_rate_2 = 0

        # # Projection
        # self.fc1 = nn.Sequential(
        #     spectral_norm(nn.Linear(num_hidden, num_proj_hidden)),
        #     nn.BatchNorm1d(num_proj_hidden),
        #     nn.ReLU(inplace=True),
        # )
        # self.fc2 = nn.Sequential(
        #     spectral_norm(nn.Linear(num_proj_hidden, num_hidden)),
        #     nn.BatchNorm1d(num_hidden),
        # )
        #
        # # Prediction
        # self.fc3 = nn.Sequential(
        #     spectral_norm(nn.Linear(num_hidden, num_hidden)),
        #     nn.BatchNorm1d(num_hidden),
        #     nn.ReLU(inplace=True),
        # )
        # self.fc4 = spectral_norm(nn.Linear(num_hidden, num_hidden))

        # Classifier
        self.c1 = Classifier(ft_in=num_hidden, nb_classes=nclass)

        for m in self.modules():
            self.weights_init(m)

        # par_1 = (
        #         list(self.encoder.parameters())
        #         + list(self.fc1.parameters())
        #         + list(self.fc2.parameters())
        #         + list(self.fc3.parameters())
        #         + list(self.fc4.parameters())
        # )
        par_2 = list(self.c1.parameters()) + list(self.encoder.parameters())
        # self.optimizer_1 = optim.Adam(par_1, lr=lr, weight_decay=weight_decay)
        self.optimizer_2 = optim.Adam(par_2, lr=lr, weight_decay=weight_decay)
        self = self.to(device)

        self.features = features.to(device)
        self.edge_index = self.edge_index.to(device)
        self.labels = self.labels.to(device)

        for i in range(len(self.sens_list)):
            self.sens_list[i]=self.sens_list[i].to(device)

    def weights_init(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight.data)
            if m.bias is not None:
                m.bias.data.fill_(0.0)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.encoder(x, edge_index)

    # def projection(self, z):
    #     z = self.fc1(z)
    #     z = self.fc2(z)
    #     return z

    # def prediction(self, z):
    #     z = self.fc3(z)
    #     z = self.fc4(z)
    #     return z

    def classifier(self, z):
        return self.c1(z)

    def normalize(self, x):
        val = torch.norm(x, p=2, dim=1).detach()
        x = x.div(val.unsqueeze(dim=1).expand_as(x))
        return x

    # def D_entropy(self, x1, x2):
    #     x2 = x2.detach()
    #     return (
    #             -torch.max(F.softmax(x2), dim=1)[0]
    #             * torch.log(torch.max(F.softmax(x1), dim=1)[0])
    #     ).mean()

    # def D(self, x1, x2):  # negative cosine similarity
    #     return -F.cosine_similarity(x1, x2.detach(), dim=-1).mean()

    # def loss(self, z1: torch.Tensor, z2: torch.Tensor, z3: torch.Tensor, e_1, e_2, idx):
    #
    #     # projector
    #     p1 = self.projection(z1)
    #     p2 = self.projection(z2)
    #
    #     # predictor
    #     h1 = self.prediction(p1)
    #     h2 = self.prediction(p2)
    #
    #     # classifier
    #     c1 = self.classifier(z1)
    #
    #     l1 = self.D(h1[idx], p2[idx]) / 2
    #     l2 = self.D(h2[idx], p1[idx]) / 2
    #     l3 = F.cross_entropy(c1[idx], z3[idx].squeeze().long().detach())
    #
    #     return self.sim_coeff * (l1 + l2), l3

    def forwarding_predict(self, emb):

        # classifier
        c1 = self.classifier(emb)

        return c1

    def fit(self, epochs=300,epoch_times=None):
        best_loss = 100
        if epoch_times is None:
            epoch_times = []

        for epoch in range(epochs + 1):
            epoch_start_time = time.time()  # 记录epoch开始时间
            sim_loss = 0

            self.train()
            self.optimizer_2.zero_grad()
            edge_index_1 = self.edge_index
            x_1 = self.features

            # classifier
            z1 = self.forward(x_1, edge_index_1)
            c1 = self.classifier(z1)

            # Binary Cross-Entropy
            cl_loss = F.binary_cross_entropy_with_logits(
                c1[self.idx_train],
                self.labels[self.idx_train].unsqueeze(1).float().to(self.device),
            )

            cl_loss.backward()
            self.optimizer_2.step()

            epoch_end_time = time.time()  # 记录epoch结束时间
            epoch_duration = epoch_end_time - epoch_start_time
            epoch_times.append(epoch_duration)  # 记录epoch时间
            # Validation
            self.eval()
            z_val = self.forward(self.features, self.edge_index)
            c_val = self.classifier(z_val)
            val_loss = F.binary_cross_entropy_with_logits(
                c_val[self.idx_val],
                self.labels[self.idx_val].unsqueeze(1).float().to(self.device),
            )

            # if epoch % 100 == 0:
            #     print(f"[Train] Epoch {epoch}: train_c_loss: {cl_loss:.4f} | val_c_loss: {val_loss:.4f}")

            if val_loss < best_loss:
                self.val_loss = val_loss.item()

                best_loss = val_loss
                if not os.path.exists("trained_model"):
                    os.makedirs("trained_model")
                torch.save(self.state_dict(), f"trained_model/tmp_weights_GNN_{self.encoder_name}_{self.args.dataset}.pt")
        return self, epoch_times

    def predict(self):

        self.load_state_dict(torch.load(f"trained_model/tmp_weights_GNN_{self.encoder_name}_{self.args.dataset}.pt"))
        self.eval()
        emb = self.forward(
            self.features.to(self.device), self.edge_index.to(self.device)
        )
        output = self.forwarding_predict(emb)

        output_preds = (
            (output.squeeze() > 0)
            .type_as(self.labels)[self.idx_test]
            .detach()
            .cpu()
            .numpy()
        )
        output_logits =output.squeeze().detach().cpu().numpy()


        labels = self.labels.detach().cpu().numpy()
        idx_test = self.idx_test
        # 计算所有指标
        metrics = compute_all_metrics(
            logits=output_logits,
            labels=labels,
            sens_list=self.sens_list,
            idx_test=idx_test,
            sens_pairs=zip(self.args.sens_a, self.args.sens_b) if hasattr(self.args, 'sens_a') else None
        )

        # 添加嵌入向量到结果中
        metrics['embeddings'] = emb.detach().cpu().numpy()

        return metrics
        '''
        F1 = f1_score(labels[idx_test], output_preds)
        ACC = accuracy_score(
            labels[idx_test],
            output_preds,
        )
        try:
            AUCROC = roc_auc_score(labels[idx_test], output_logits[idx_test])
        except:
            AUCROC = "nan"

        # 使用第一个敏感属性计算组内指标（保持与原来兼容）
        ACC_sens0, AUCROC_sens0, F1_sens0, ACC_sens1, AUCROC_sens1, F1_sens1 = self.predict_sens_group(output_preds, idx_test, self.sens_list[0])


        SP_list, EO_list, RB_list =[], [], []
        DTO_DP_ACC, DTO_EO_ACC, DTO_DP_AUC, DTO_EO_AUC, DTO_DP_F1, DTO_EO_F1 = [], [], [], [], [], []
        u_f = 1
        u_p = 1
        for sens_attr in self.sens_list:
            # 计算SP和EO
            sp, eo = self.fair_metric_single(output_preds, labels[idx_test], sens_attr[idx_test].detach().cpu().numpy())
            # 计算RB
            rb = self.calculate_RB(emb, sens_attr, idx_test)

            SP_list.append(sp)
            EO_list.append(eo)
            RB_list.append(rb)
            # # 计算DTO
            DTO_DP_ACC.append(DTO(1-sp, ACC, u_f, u_p)[0])
            DTO_EO_ACC.append(DTO(1-eo, ACC, u_f, u_p)[0])
            DTO_DP_AUC.append(DTO(1-sp, AUCROC, u_f, u_p)[0])
            DTO_EO_AUC.append(DTO(1-eo, AUCROC, u_f, u_p)[0])
            DTO_DP_F1.append(DTO(1-sp, F1, u_f, u_p)[0])
            DTO_EO_F1.append(DTO(1-eo, F1, u_f, u_p)[0])
        # ACC_sens0, AUCROC_sens0, F1_sens0, ACC_sens1, AUCROC_sens1, F1_sens1 = (
        #     self.predict_sens_group(output_preds, idx_test)
        # )

        # SP, EO = self.fair_metric(
        #     output_preds,
        #     self.labels[idx_test].detach().cpu().numpy(),
        #     self.sens[idx_test].detach().cpu().numpy(),
        # )

        return (
            ACC,
            AUCROC,
            F1,
            ACC_sens0,
            AUCROC_sens0,
            F1_sens0,
            ACC_sens1,
            AUCROC_sens1,
            F1_sens1,
            # SP,
            # EO,
            SP_list,  # 多敏感属性的SP列表
            EO_list,  # 多敏感属性的EO列表
            RB_list,  # 多敏感属性的RB列表
            DTO_DP_ACC, DTO_EO_ACC, DTO_DP_AUC, DTO_EO_AUC, DTO_DP_F1, DTO_EO_F1,
            emb  # 节点嵌入
        )
'''
    def calculate_RB(self, h, sens, idx_test):
        """
        计算单个敏感属性的RB指标

        参数:
        h: 学习到的嵌入表示
        sens: 单个敏感属性
        idx_test: 测试集索引

        返回:
        该敏感属性的RB值
        """
        input_dim = h.shape[1]
        rb_model = SimpleNN(input_dim).to(self.device)
        optimizer = torch.optim.Adam(rb_model.parameters(), lr=0.001, weight_decay=1e-5)
        criterion = nn.BCEWithLogitsLoss()

        # 确保h已从原始计算图分离
        h = h.detach().to(self.device)
        sens = sens.to(self.device)
        idx_test = idx_test.to(self.device)

        # 训练简单神经网络
        for _ in range(100):  # 训练100个epoch
            rb_model.train()
            optimizer.zero_grad()
            output = rb_model(h[idx_test])
            loss = criterion(output, sens[idx_test].unsqueeze(1).float())
            loss.backward()
            optimizer.step()

        # 计算RB指标
        rb_model.eval()
        with torch.no_grad():
            output = rb_model(h[idx_test])
        acc_rb = accuracy(output, sens[idx_test])
        return acc_rb.item()

    # 新增单敏感属性公平性计算方法
    def fair_metric_single(self, pred, labels, sens):
        """
        计算单个敏感属性的公平性指标

        参数:
        pred: 预测结果
        labels: 真实标签
        sens: 单个敏感属性

        返回:
        (SP, EO) 统计均等差异和平等机会差异
        """
        idx_s0 = sens == 0
        idx_s1 = sens == 1
        idx_s0_y1 = np.bitwise_and(idx_s0, labels == 1)
        idx_s1_y1 = np.bitwise_and(idx_s1, labels == 1)

        parity = abs(sum(pred[idx_s0]) / sum(idx_s0) - sum(pred[idx_s1]) / sum(idx_s1))
        equality = abs(sum(pred[idx_s0_y1]) / sum(idx_s0_y1) - sum(pred[idx_s1_y1]) / sum(idx_s1_y1))

        return parity.item(), equality.item()

    def fair_metric(self, pred, labels, sens):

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

    def predict_sens_group(self, output, idx_test, sens_attr):
        """
            计算指定敏感属性的组内指标

            参数:
            output: 模型输出
            idx_test: 测试集索引
            sens_attr: 指定的敏感属性

            返回:
            敏感属性0和1组的评估指标
            """
        # pred = self.lgreg.predict(self.embs[idx_test])
        pred = output
        sens = sens_attr.detach().cpu().numpy()
        result = []

        for sens_val in [0, 1]:
            mask = (sens[idx_test] == sens_val)
            if mask.sum() == 0:  # 避免空组
                result.extend([0, 0, 0])
                continue

            group_labels = self.labels[idx_test][mask].detach().cpu().numpy()
            group_preds = pred[mask]

            F1 = f1_score(group_labels, group_preds)
            ACC = accuracy_score(group_labels, group_preds)

            try:
                AUCROC = roc_auc_score(group_labels, group_preds)
            except:
                AUCROC = "nan"
            result.extend([ACC, AUCROC, F1])

        # for sens in [0, 1]:
        #     F1 = f1_score(
        #         self.labels[idx_test][self.sens[idx_test] == sens]
        #         .detach()
        #         .cpu()
        #         .numpy(),
        #         pred[self.sens[idx_test] == sens],
        #         average="micro",
        #     )
        #     ACC = accuracy_score(
        #         self.labels[idx_test][self.sens[idx_test] == sens]
        #         .detach()
        #         .cpu()
        #         .numpy(),
        #         pred[self.sens[idx_test] == sens],
        #     )
        #     try:
        #         AUCROC = roc_auc_score(
        #             self.labels[idx_test][self.sens[idx_test] == sens]
        #             .detach()
        #             .cpu()
        #             .numpy(),
        #             pred[self.sens[idx_test] == sens],
        #         )
        #     except:
        #         AUCROC = "nan"
        #     result.extend([ACC, AUCROC, F1])

        return result


def drop_feature(x, drop_prob, sens_idx, sens_flag=True):
    drop_mask = (
            torch.empty((x.size(1),), dtype=torch.float32, device=x.device).uniform_(0, 1)
            < drop_prob
    )

    x = x.clone()
    drop_mask[sens_idx] = False

    x[:, drop_mask] += torch.ones(1).normal_(0, 1).to(x.device)

    # Flip sensitive attribute
    if sens_flag:
        x[:, sens_idx] = 1 - x[:, sens_idx]

    return x