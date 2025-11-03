import torch
import random
import numpy as np
from collections import OrderedDict

# Trimmed mean
def trimmed_mean(param):
    """
    Trimmed mean method
    :param param:
    :return:
    """
    # 合并多个 Tensor 成一个更大的 Tensor，创建一个新的维度用于区分不同的 Tensor
    combined_tensor = torch.stack(param, dim=0)
    # 获取合并后的 Tensor 的尺寸
    combined_shape = combined_tensor.shape

    # 将合并后的 Tensor 转换成二维 Tensor，每行对应一个 Tensor 的所有元素
    flattened_tensor = combined_tensor.view(combined_shape[0], -1)

    # 排序
    flattened_tensor_list = flattened_tensor.cpu().numpy().tolist()
    avg_layer_params = [0] * len(flattened_tensor_list[0])
    for j in range(0, len(flattened_tensor_list[0])):
        tmp_sorted = []
        for i in range(0, len(flattened_tensor_list)):
            tmp_sorted.append(flattened_tensor_list[i][j])
        tmp_sorted = sorted(tmp_sorted)
        tmp_sorted = tmp_sorted[1:-1]
        avg_layer_params[j] = sum(tmp_sorted) / len(tmp_sorted)
    avg_layer_params_tensor = torch.Tensor(avg_layer_params).view(combined_shape[1:])

    return avg_layer_params_tensor


# Krum

def krum(idx, key, local_param, neighbor_param, f=0, device=None, dtype=torch.float32):
    """
    计算 Krum 得分：与该客户端参数在同一层 key 上距离最近的 n - f - 2 个邻居的 L2 距离和。
    - idx: 当前客户端在 neighbor_param 中的索引
    - key: 层名 (state_dict 的键)
    - local_param: 当前客户端该层的张量 (通常是 state_dict[key])
    - neighbor_param: 列表，元素形如 param，其中 param[0] 是该客户端的 state_dict（与你现有代码兼容）
    - f: 估计的拜占庭客户端数量
    - device/dtype: 可选，默认跟随 local_param
    返回：一个标量 tensor（在 device 上）
    """

    # ---- 统一设备/类型 ----
    if device is None:
        device = local_param.device
    local = local_param.to(device=device, dtype=dtype)

    # ---- 排除自身，收集同层邻居张量 ----
    # 注意：idx 对应 neighbor_param 的位置；若不保证一致，可单独传入 neighbors（已去自身）
    others = [p for i, p in enumerate(neighbor_param) if i != idx]
    if len(others) == 0:
        # 没有邻居，得分为 0
        return torch.tensor(0.0, device=device, dtype=dtype)

    try:
        neigh_tensors = [p[0][key].to(device=device, dtype=dtype) for p in others]
    except Exception as e:
        raise RuntimeError(f"neighbor_param 结构异常或缺少层 {key}：{e}")

    # 形状一致性（可选严格校验）
    # for t in neigh_tensors:
    #     assert t.shape == local.shape, f"Shape mismatch on layer {key}: {t.shape} vs {local.shape}"

    # ---- 计算与所有邻居的 L2 距离 ----
    # 向量化：逐个相减再范数
    # 这里用列表推导+stack，直观且足够快；如需更快可进一步堆叠并用平方和再开方
    diffs = torch.stack([torch.norm(local - t) for t in neigh_tensors], dim=0)

    # ---- Krum 核心：选取最近的 m = n-1-f-2 个邻居（n-1 是已去自身后的邻居数）----
    n_others = diffs.numel()
    m = n_others - f - 2
    if m <= 0:
        # 邻居过少或 f 设太大：退化为跟所有邻居的距离和
        score = diffs.sum()
    else:
        # 取最小的 m 个距离求和（而不是随机抽样）
        # 使用 topk(largest=False) 得到最小 m 个
        vals, _ = torch.topk(diffs, k=m, largest=False, sorted=False)
        score = vals.sum()

    return score  # 标量 tensor（在 device 上）



# ---------- 通用小工具 ----------

def _sign_histogram(vec: torch.Tensor):
    s = torch.sign(vec)
    n = s.numel()
    return torch.tensor([
        (s == 1).sum().item() / n,
        (s == 0).sum().item() / n,
        (s == -1).sum().item() / n,
    ], dtype=torch.float32, device=vec.device)


def _kl(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8):
    # KL(p||q) with natural log
    p = torch.clamp(p, eps, 1.0);
    q = torch.clamp(q, eps, 1.0)
    p = p / p.sum();
    q = q / q.sum()
    return torch.sum(p * torch.log(p / q))

def _median_norm_clip(updates, device):
    """按中位数范数裁剪（返回裁剪后的列表与中位数）"""
    norms = torch.tensor([u.norm().item() + 1e-12 for u in updates], device=device)
    med = torch.median(norms)
    clipped = []
    for u in updates:
        nu = u.norm()
        clipped.append(u if nu <= med else u * (med / (nu + 1e-12)))
    return clipped, med

def compute_local_weight_by_kl(w_local_t, w_global_t, w_global_tm1=None, w_local_tm1=None,
                               alpha_ref: float = 0.5, temperature: float = 1.0,
                               kl_thresh: float = None):
    """
    返回 (theta, kl_score)，本地KL自筛权重。
    自动将参与计算的所有张量对齐到同一 device 和 dtype（以 w_local_t 为准）。
    """
    import torch

    # ---- 小工具：设备/类型对齐 + 展平拼接 ----
    def _to_like(t: torch.Tensor, ref: torch.Tensor):
        if t.device != ref.device or t.dtype != ref.dtype:
            t = t.to(device=ref.device, dtype=ref.dtype)
        return t

    def _flat(sd: dict):
        # 按 w_local_t 的 key 顺序展平；确保与 ref 的 key 一致
        vecs = []
        for k in keys:
            v = sd[k]
            v = _to_like(v, ref_tensor)
            vecs.append(v.detach().flatten())
        return torch.cat(vecs)

    def _sign_histogram(vec: torch.Tensor):
        s = torch.sign(vec)
        n = s.numel()
        return torch.tensor([
            (s == 1).sum().item()/n,
            (s == 0).sum().item()/n,
            (s == -1).sum().item()/n,
        ], device=vec.device, dtype=torch.float32)

    def _kl(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8):
        p = torch.clamp(p, eps, 1.0); q = torch.clamp(q, eps, 1.0)
        p = p / p.sum(); q = q / q.sum()
        return torch.sum(p * torch.log(p / q))

    # ---- 以 w_local_t 的第一个参数确定“标准设备/类型” ----
    first_key = next(iter(w_local_t.keys()))
    ref_tensor = w_local_t[first_key]
    device = ref_tensor.device
    dtype  = ref_tensor.dtype
    keys = list(w_local_t.keys())

    # ---- 假定 key 集一致；若不一致可在此加断言/交集对齐 ----
    # keys = [k for k in w_local_t.keys() if k in w_global_t]  # 如需稳妥

    # 当前 Δ_u^t
    delta_t = _flat({k: w_local_t[k] - _to_like(w_global_t[k], ref_tensor) for k in keys})
    hist_t = _sign_histogram(delta_t)

    # 构造本地参照分布
    refs = []
    if w_global_tm1 is not None:
        delta_g = _flat({k: _to_like(w_global_t[k], ref_tensor) - _to_like(w_global_tm1[k], ref_tensor) for k in keys})
        refs.append(_sign_histogram(delta_g))
    if (w_local_tm1 is not None) and (w_global_tm1 is not None):
        delta_lm1 = _flat({k: _to_like(w_local_tm1[k], ref_tensor) - _to_like(w_global_tm1[k], ref_tensor) for k in keys})
        refs.append(_sign_histogram(delta_lm1))

    if len(refs) == 0:
        p_ref = hist_t.detach()
    elif len(refs) == 1:
        p_ref = refs[0]
    else:
        p_ref = alpha_ref * refs[0] + (1.0 - alpha_ref) * refs[1]

    kl_score = _kl(p_ref, hist_t)
    theta = torch.exp(- kl_score / max(1e-8, float(temperature)))

    if (kl_thresh is not None) and (kl_score.item() > kl_thresh):
        theta = torch.tensor(0.0, device=device, dtype=torch.float32)

    return float(theta.item()), float(kl_score.item())

def based_KL_centralized(w_locals, w_global, drop_top_q: float = 0.2, temperature: float = 1.0, norm_clip: bool = True):
    """
    SignGuard 启发：用“所有客户端Δ的符号直方图均值”做参照，再做 KL 排序 + 过滤 + softmax 加权聚合 + 中位数范数裁剪。

    Args:
        w_locals: list[OrderedDict]，本轮各客户端模型（或更新后的参数）
        w_global: OrderedDict，本轮聚合前全局参数
        drop_top_q: 丢弃 KL 最大的比例（如 0.2）
        temperature: 权重 softmax 温度
        norm_clip: 是否启用按中位数的范数裁剪

    Returns:
        OrderedDict 聚合后的权重
    """
    device = next(iter(w_global.values())).device
    n = len(w_locals)

    # 1) 逐客户端拼接 Δ_i = (w_i - w_g) 并做符号直方图
    feats = []
    deltas_per_client = []
    for i in range(n):
        deltas = []
        for k in w_global.keys():
            deltas.append((w_locals[i][k] - w_global[k]).detach().flatten())
        delta_all = torch.cat(deltas)
        deltas_per_client.append(delta_all)
        feats.append(_sign_histogram(delta_all))
    feats = torch.stack(feats, dim=0)  # [n,3]

    # 2) 共识参照分布（均值更鲁棒）
    p_ref = feats.mean(dim=0)

    # 3) 按 KL(reference || client) 评分
    kl = torch.stack([_kl(p_ref, feats[i]) for i in range(n)])  # [n]

    # 4) 预过滤（丢弃 KL 最大的 top-q）
    order = torch.argsort(kl)                # 升序
    keep = order[: max(1, n - int(np.floor(drop_top_q * n)))]
    kept_kl = kl[keep]

    # 5) 权重 softmax(-KL/T)
    weights = torch.nn.functional.softmax(-kept_kl / max(1e-8, float(temperature)), dim=0)  # [|keep|]

    # 6) 分层聚合 + 可选中位数裁剪
    w_avg = OrderedDict()
    for k in w_global.keys():
        updates_k = [(w_locals[int(i)][k] - w_global[k]).detach() for i in keep]
        if norm_clip:
            updates_k, _ = _median_norm_clip(updates_k, device)
        agg = torch.zeros_like(w_global[k], dtype=torch.float32, device=device)
        for j, i in enumerate(keep):
            agg = agg + weights[j] * (w_global[k] + updates_k[j])
        w_avg[k] = agg
    return w_avg

# ---------- 方案 B：DFL/安全聚合场景的“本地可观测代理参照”筛选（无需看他人梯度） ----------

def based_KL_decentralized_local(w_local_t: OrderedDict,
                                 w_global_t: OrderedDict,
                                 w_global_tm1: OrderedDict = None,
                                 w_local_tm1: OrderedDict = None,
                                 alpha_ref: float = 0.5,
                                 kl_thresh: float = 0.15):
    """
    仅凭“本地 + 上一轮信息”做 SignGuard 风格的一致性判别，输出：是否接纳本地更新 + 一个本地权重。

    思路：构造本地可见参照分布 p_ref_local = alpha * Hist(sign(Δ_global)) + (1-alpha) * Hist(sign(Δ_local_tm1)),
          其中 Δ_global = w_global_t - w_global_tm1；Δ_local_tm1 = w_local_tm1 - w_global_tm1。
          再计算 KL(p_ref_local || Hist(sign(Δ_local_t)))，若 KL 超阈值则判为离群（拒收/降权）。

    Args:
        w_local_t: 本轮本地模型
        w_global_t: 本轮全局模型（或邻域共识模型）
        w_global_tm1: 上一轮全局（若 None，则 fallback 为仅用 Δ_local_tm1 的参照 / 或仅当前）
        w_local_tm1: 上一轮本地模型（可为 None）
        alpha_ref: 参照混合的权重（0~1）
        kl_thresh: 判别阈值，越小越严格

    Returns:
        (accept: bool, weight: float)
    """
    device = next(iter(w_local_t.values())).device

    # 当前本地 Δ_t
    delta_t = torch.cat([(w_local_t[k] - w_global_t[k]).detach().flatten() for k in w_global_t.keys()])
    hist_t = _sign_histogram(delta_t)

    # 构造本地参照分布
    refs = []
    if w_global_tm1 is not None:
        delta_g = torch.cat([(w_global_t[k] - w_global_tm1[k]).detach().flatten() for k in w_global_t.keys()])
        refs.append(_sign_histogram(delta_g))
    if w_local_tm1 is not None and w_global_tm1 is not None:
        delta_lm1 = torch.cat([(w_local_tm1[k] - w_global_tm1[k]).detach().flatten() for k in w_global_t.keys()])
        refs.append(_sign_histogram(delta_lm1))

    if len(refs) == 0:
        # 没有历史，只能用当前自身直方图做“平滑”参照（退路）
        p_ref = hist_t.detach()
    elif len(refs) == 1:
        p_ref = refs[0]
    else:
        p_ref = alpha_ref * refs[0] + (1.0 - alpha_ref) * refs[1]

    score = _kl(p_ref, hist_t).item()
    accept = bool(score <= kl_thresh)

    # 将分数映射为权重（小 KL -> 大权重）
    # 你也可改成阶梯：accept=1.0, reject=0.0
    weight = float(torch.softmax(torch.tensor([-score]), dim=0).item())
    return accept, weight
