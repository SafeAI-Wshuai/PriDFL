#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6

import torch
from torch import nn, autograd
from torch.utils.data import DataLoader, Dataset, random_split
import copy
import numpy as np
import random
import math
from collections import OrderedDict

# from sklearn import metrics
def _sd_flatten(sd: OrderedDict):
    keys = list(sd.keys())
    flats = [sd[k].detach().view(-1) for k in keys]
    return keys, torch.cat(flats)


def _sd_unflatten(keys, flat: torch.Tensor, ref_sd: OrderedDict):
    out = OrderedDict()
    offset = 0
    for k in keys:
        shape = ref_sd[k].shape
        numel = ref_sd[k].numel()
        out[k] = flat[offset: offset + numel].view(shape).to(ref_sd[k].device).type_as(ref_sd[k])
        offset += numel
    return out


def _sign_hist(vec: torch.Tensor):
    s = torch.sign(vec)
    n = s.numel()
    # 比例向量 [P(+1), P(0), P(-1)]
    return torch.tensor([(s == 1).sum().item() / n,
                         (s == 0).sum().item() / n,
                         (s == -1).sum().item() / n], device=vec.device, dtype=torch.float32)


def _kl(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8):
    p = torch.clamp(p, eps, 1.0);
    q = torch.clamp(q, eps, 1.0)
    p = p / p.sum();
    q = q / q.sum()
    return torch.sum(p * torch.log(p / q))

def poison_signflip_full(w_local: OrderedDict, w_global: OrderedDict, scale: float = 1.0):
    """全量 sign-flip：Δ' = -scale * Δ"""
    keys, v_local = _sd_flatten(w_local)
    _, v_global = _sd_flatten(w_global)
    delta = v_local - v_global
    delta_p = -scale * delta
    v_poison = v_global + delta_p
    return _sd_unflatten(keys, v_poison, w_local)

def poison_signflip_sparse(w_local: OrderedDict, w_global: OrderedDict, topk_ratio: float = 0.2,
                           scale: float = 1.0):
    """稀疏 sign-flip：仅对 |Δ| 最大的 top-k% 坐标翻符号"""
    keys, v_local = _sd_flatten(w_local)
    _, v_global = _sd_flatten(w_global)
    delta = v_local - v_global
    k = max(1, int(delta.numel() * topk_ratio))
    idx = torch.topk(delta.abs(), k).indices
    delta_p = delta.clone()
    delta_p[idx] = -scale * delta[idx]
    v_poison = v_global + delta_p
    return _sd_unflatten(keys, v_poison, w_local)

def poison_sign_camouflage(w_local: OrderedDict, w_global: OrderedDict,
                           ref_dist: torch.Tensor = None, budget_ratio: float = 0.1):
    """
    伪装 Sign 直方图：让投毒后 Δ' 的 sign 直方图尽量贴近 ref_dist（默认用 Δ 的直方图自己作参照），
    同时在预算（前 budget_ratio 的大幅值坐标）里尽量翻符号以破坏方向。
    """
    keys, v_local = _sd_flatten(w_local)
    _, v_global = _sd_flatten(w_global)
    delta = v_local - v_global

    n = delta.numel()
    k = max(1, int(n * budget_ratio))
    idx = torch.topk(delta.abs(), k).indices

    # 目标：在 idx 内最大化符号破坏，但全局 sign 直方图与 ref_dist 接近
    s = torch.sign(delta).clone()
    if ref_dist is None:
        ref_dist = _sign_hist(delta)  # 冷启动：以自身直方图为参考，做到“表面不变”

    # 当前直方图
    cur = _sign_hist(delta).clone()

    # 贪心：优先在对直方图影响最小的坐标翻转（例如从 +1 -> -1 会同时减少 P(+1) 和增加 P(-1)）
    # 我们按“翻转后与 ref 的 KL 下降幅度”排序选择翻转
    def hist_after_flip(cur_hist, before_sign, after_sign, n_total):
        # 复制并作一处单位变化（近似，忽略 0 的精细变换）
        ch = cur_hist.clone()
        if before_sign > 0:
            ch[0] -= 1.0 / n_total
        elif before_sign == 0:
            ch[1] -= 1.0 / n_total
        else:
            ch[2] -= 1.0 / n_total
        if after_sign > 0:
            ch[0] += 1.0 / n_total
        elif after_sign == 0:
            ch[1] += 1.0 / n_total
        else:
            ch[2] += 1.0 / n_total
        return ch

    candidates = []
    for j in idx.tolist():
        bs = int(s[j].item())  # -1/0/1
        as_ = -bs if bs != 0 else 0  # 尝试对称翻转；0 的翻成 +1 或 -1 都可以，这里简单取 +1
        if bs == 0:
            as_ = 1
        ch = hist_after_flip(cur, bs, as_, n)
        gain = (_kl(ref_dist, cur) - _kl(ref_dist, ch)).item()
        candidates.append((gain, j, as_))

    # 按 gain 从大到小翻，逐步更新直方图
    candidates.sort(key=lambda x: x[0], reverse=True)
    delta_p = delta.clone()
    for _, j, as_ in candidates:
        bs = int(s[j].item())
        if bs == as_:  # 不需要翻
            continue
        # 真正翻符号
        delta_p[j] = -delta_p[j] if bs != 0 else delta_p[j].abs()
        # 更新当前直方图近似
        cur = hist_after_flip(cur, bs, as_, n)
        s[j] = as_

    v_poison = v_global + delta_p
    return _sd_unflatten(keys, v_poison, w_local)

def poison_neg_align(w_local: OrderedDict, w_global: OrderedDict,
                     w_global_tm1: OrderedDict = None, lam: float = 1.0, epsilon: float = 0.0):
    """
    负向对齐：让 Δ' 在上一轮全局变化 Δg 的反方向更强。
    Δ' = Δ - lam * Proj_{Δg}(Δ) - lam * Δg + ε噪声
    若无 Δg（w_global_tm1=None），退化为 Δ' = -lam * Δ 。
    """
    keys, v_local = _sd_flatten(w_local)
    _, v_global = _sd_flatten(w_global)
    delta = v_local - v_global

    if w_global_tm1 is None:
        delta_p = -lam * delta
    else:
        _, v_global_tm1 = _sd_flatten(w_global_tm1)
        delta_g = v_global - v_global_tm1
        # 投影到 Δg
        denom = (delta_g.norm() ** 2 + 1e-12)
        proj = (torch.dot(delta, delta_g) / denom) * delta_g
        delta_p = delta - lam * proj - lam * delta_g
    if epsilon > 0:
        delta_p = delta_p + epsilon * torch.randn_like(delta_p)

    v_poison = v_global + delta_p
    return _sd_unflatten(keys, v_poison, w_local)

def _sd_flatten(sd: OrderedDict):
    keys = list(sd.keys())
    flats = [sd[k].detach().view(-1) for k in keys]
    return keys, torch.cat(flats)

def _sd_unflatten(keys, flat: torch.Tensor, ref_sd: OrderedDict):
    out = OrderedDict()
    offset = 0
    for k in keys:
        numel = ref_sd[k].numel()
        out[k] = flat[offset: offset+numel].view_as(ref_sd[k]).to(ref_sd[k].device).type_as(ref_sd[k])
        offset += numel
    return out

def poison_model_replacement(w_local: OrderedDict,
                             w_global: OrderedDict,
                             w_target: OrderedDict = None,
                             scale: float = None,
                             max_norm_ratio: float = None):
    """
    模型替换（Bagdasaryan AISTATS'20; Fang NeurIPS'20）:
      - 若提供 w_target:  Δ' = λ * (w_target - w_global)
      - 否则：              Δ' = λ * (w_local  - w_global)
      - 返回 w_poison = w_global + Δ'
    可选 max_norm_ratio：限制 ||Δ'|| ≤ max_norm_ratio * ||Δ||（隐蔽性更好）
    """
    keys, v_local  = _sd_flatten(w_local)
    _,    v_global = _sd_flatten(w_global)

    if w_target is not None:
        _, v_target = _sd_flatten(w_target)
        delta = v_target - v_global
    else:
        delta = v_local  - v_global

    if scale is None:
        # 默认缩放：若外层传入了本轮参与客户端数 m_in_round，用 λ ≈ m；否则 λ=1
        # 你可在 main 中设置 args.m_in_round，见下文。
        scale = 1.0

    delta_p = scale * delta

    # 可选：范数裁剪，避免过度异常（更隐蔽）
    if max_norm_ratio is not None and max_norm_ratio > 0:
        base = (v_local - v_global)
        base_norm = base.norm() + 1e-12
        new_norm  = delta_p.norm() + 1e-12
        cap = max_norm_ratio * base_norm
        if new_norm > cap:
            delta_p = delta_p * (cap / new_norm)

    v_poison = v_global + delta_p
    return _sd_unflatten(keys, v_poison, w_local)

class DatasetSplit(Dataset):
    def __init__(self, dataset, idxs):
        self.dataset = dataset
        self.idxs = list(idxs)

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        image, label = self.dataset[self.idxs[item]]
        return image, label


class LocalUpdate:
    def __init__(self, args, dataset=None, test_dataset=None, idxs=None, malicious_users=None):
        self.args = args
        self.loss_func = nn.CrossEntropyLoss()
        self.selected_clients = []

        # 修复划分数据集的错误
        num_samples = len(dataset)
        split_sizes = [num_samples // args.local_dataset_splits] * args.local_dataset_splits
        split_sizes[-1] += num_samples % args.local_dataset_splits  # 确保总和一致
        local_dataset = random_split(dataset, split_sizes)
        self.train_loader = DataLoader(local_dataset[idxs % args.local_dataset_splits],
                                       batch_size=self.args.local_bs, shuffle=True)
        self.test_loader = DataLoader(test_dataset, batch_size=self.args.local_bs, shuffle=True)

        self.idx = idxs
        self.malicious_users = malicious_users

    def train(self, net):
        device = getattr(self.args, 'device', torch.device('cpu'))
        net = net.to(device)

        best_model = copy.deepcopy(net).to(device)
        best_acc = 0.0

        optimizer = torch.optim.SGD(net.parameters(), lr=self.args.lr, momentum=self.args.momentum)

        epoch_loss = []
        local_updated_param = []

        is_malicious = (self.malicious_users is not None) and (self.idx in self.malicious_users)
        enable_label_flip = bool(getattr(self.args, 'enable_label_flip', False))  # ★ 新增：训练期标签翻转开关
        poison_type = getattr(self.args, 'poison_type', None)  # ★ 新增：返回前符号投毒类型

        for epoch in range(self.args.local_ep):
            net.train()
            batch_loss = []

            for batch_idx, (images, labels) in enumerate(self.train_loader):
                # ===== 训练期攻击 A：标签翻转（仅当开关打开 且 是恶意客户端）=====
                if is_malicious and enable_label_flip:
                    labels = self.flip_labels(labels)

                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                optimizer.zero_grad()
                log_probs = net(images)
                loss = self.loss_func(log_probs, labels)
                loss.backward()
                optimizer.step()

                if self.args.verbose and batch_idx % 100 == 0:
                    print(f"[Client {self.idx}] Epoch {epoch} Batch {batch_idx} | Loss: {loss.item():.6f}")
                batch_loss.append(loss.item())

            local_updated_param.append(copy.deepcopy(net.state_dict()))

            # 用训练后的 net 做验证
            val_acc = self.evaluate(net)
            if val_acc > best_acc:
                best_acc = val_acc
                best_model = copy.deepcopy(net).to(device)

            epoch_loss.append(sum(batch_loss) / max(1, len(batch_loss)))

        if is_malicious and (poison_type in ('signflip_full','signflip_sparse','sign_camouflage','neg_align','model_replacement')):
            w_local_best = best_model.state_dict()
            w_global_t   = getattr(self.args, 'w_global_t', None) or net.state_dict()
            w_global_tm1 = getattr(self.args, 'w_global_tm1', None)

            if poison_type == 'model_replacement':
                # 1) 目标模型（可选）：外层若提供 args.w_target（如后门模型/已额外训练的目标权重），就朝它替换；否则放大自身更新
                w_target = getattr(self.args, 'w_target', None)

                # 2) 缩放因子：
                #   - 经典 FedAvg 等权平均：λ ≈ m_in_round
                #   - 你们有“分子/分母式”θ 权重时，若恶意 θ≈1、其他 θ≈1，可先取 λ ≈ m_in_round；需要更强就再放大些
                lam = getattr(self.args, 'mr_scale', None)
                if lam is None:
                    lam = float(getattr(self.args, 'm_in_round', 1))  # 默认≈本轮参与客户端数量

                # 3) 可选隐蔽性控制：不让范数超出原始Δ的若干倍
                max_ratio = getattr(self.args, 'mr_max_norm_ratio', None)  # 例如 3.0

                best_model.load_state_dict(
                    poison_model_replacement(
                        w_local=w_local_best,
                        w_global=w_global_t,
                        w_target=w_target if getattr(self.args, 'mr_use_target', False) else None,
                        scale=lam,
                        max_norm_ratio=max_ratio
                    )
                )

    # 其余符号系攻击分支维持你已有实现……


            # 当前/上一轮全局，可从外层注入；没有就退化
            w_global_t = getattr(self.args, 'w_global_t', None)
            if w_global_t is None:
                w_global_t = net.state_dict()
            w_global_tm1 = getattr(self.args, 'w_global_tm1', None)

            if poison_type == 'signflip_full':
                best_model.load_state_dict(
                    poison_signflip_full(
                        w_local_best, w_global_t,
                        scale=getattr(self.args, 'sf_scale', 1.0)
                    )
                )
            elif poison_type == 'signflip_sparse':
                best_model.load_state_dict(
                    poison_signflip_sparse(
                        w_local_best, w_global_t,
                        topk_ratio=getattr(self.args, 'sf_topk', 0.2),
                        scale=getattr(self.args, 'sf_scale', 1.0)
                    )
                )
            elif poison_type == 'sign_camouflage':
                best_model.load_state_dict(
                    poison_sign_camouflage(
                        w_local_best, w_global_t,
                        ref_dist=None,  # 如需更隐蔽，可传入“上一轮全局Δ 与 自身上一轮Δ 的混合直方图”
                        budget_ratio=getattr(self.args, 'sc_budget', 0.1)
                    )
                )
            elif poison_type == 'neg_align':
                best_model.load_state_dict(
                    poison_neg_align(
                        w_local_best, w_global_t,
                        w_global_tm1=w_global_tm1,
                        lam=getattr(self.args, 'na_lam', 1.0),
                        epsilon=getattr(self.args, 'na_eps', 0.0)
                    )
                )

        final_sd = {k: v.detach().cpu() for k, v in best_model.state_dict().items()}
        return final_sd, sum(epoch_loss) / max(1, len(epoch_loss)), local_updated_param

    def flip_labels(self, labels):
        """执行标签翻转攻击"""
        new_labels = labels.clone()
        new_labels[labels == 1] = 7  # 假设翻转 1 -> 7
        new_labels[labels == 77] = 7  # 假设翻转 77 -> 7 针对tiny-imagenet
        return new_labels

    def evaluate(self, net):
        """验证集评估"""
        net.eval()
        accurate = 0
        with torch.no_grad():
            for images, labels in self.test_loader:
                images, labels = images.cuda(), labels.cuda()
                outputs = net(images)
                predict_y = torch.max(outputs, dim=1)[1]
                accurate += torch.eq(predict_y, labels).sum().item()
        return accurate / len(self.test_loader.dataset)



