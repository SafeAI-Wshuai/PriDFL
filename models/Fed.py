#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6
import os
from collections import OrderedDict

from tqdm import tqdm

import copy
import time
import torch

# from springproofs.main import proof_verify, proof_gen
from utils.CRT import CRT
from utils.ringallreduce import Ring_Allreduce
from utils.options import args_parser
from phe import paillier
import math
import numpy as np
import torch

from utils.CRT import CRT
from utils.ringallreduce import Ring_Allreduce
import random
from utils.shamir_secret_sharing_with_array import generate_shares, re_construct
from utils.shamir_secret_sharing import shamir_reconstruct_secret, shamir_distribute_shares
from utils.crt_tensors import *
from utils.NTT_share import *
from utils.byzantine_robust_method import *
# from springproofs.main import proof_gen, proof_verify
from utils.byzantine_robust_method import trimmed_mean, based_KL_centralized, based_KL_decentralized_local

args = args_parser()

# 统一修改秘密共享的取整小数位
SS_digits = 6


# 生成私钥和公钥
def generate_keys(prime, primitive_root):
    private_key = random.randint(1, prime - 1)
    public_key = pow(primitive_root, private_key, prime)
    return private_key, public_key


# 计算共享密钥
def calculate_shared_secret(private_key, other_public_key, prime):
    shared_secret = pow(other_public_key, private_key, prime)
    return shared_secret


def truncate(num, digits):
    # 取小数点后digits位数
    # 加一个小数防止出现Nan情况
    gamma = 7e-7
    num = round(num + gamma, digits)
    flag = 0
    if num < 0:
        num = abs(num)
        flag = 1
        num = num * math.pow(10, digits)
    else:
        num = num * pow(10, digits)

    return num, flag


def rec_truncate(num, digits, flag):
    if flag == 1:
        num = -num / pow(10, digits)
    else:
        num /= pow(10, digits)

    return num


def secret_key_sharing(secret_list, index_low, index_high, t, n, R):
    # CRT
    crt = CRT()

    # 为随机大整数A生成符合条件的d值
    d_R = crt.find_d(index_low, index_high, n)
    # step2:计算N和M的值
    N, M = crt.findN_M(d_R, t)
    kR = crt.findk(d_R, R)

    # 秘密加入掩码
    secret_key_list = []
    for i, secret in enumerate(secret_list):
        # 增加对节点秘密的处理
        zi = secret + kR[i]
        # step1:生成符合条件的d值
        di = crt.find_d(index_low, index_high, n)
        # step2:计算N和M的值
        N, M = crt.findN_M(di, t)
        # 求k
        ki = crt.findk(di, zi)
        # 将k和d形成密钥对, []方便ringallreduce中scatter-reduce附加
        secretKey = [[(k, d)] for k, d in zip(ki, di)]

        secret_key_list.append(secretKey)

    return secret_key_list, kR


def rec_secret(secret_key_pairs, t, n):
    # CRT
    crt = CRT()
    # 恢复秘密
    # 从密钥对中提取出k和d
    result = []
    for iter, secret_key in enumerate(secret_key_pairs):
        rec_di = [secret_key_pairs[iter][i][1] for i in range(len(secret_key))]
        rec_ki = [secret_key_pairs[iter][i][0] for i in range(len(secret_key))]
        result_i = crt.CRT(rec_ki, rec_di, t, n)
        result.append(result_i)
    return result


def truncate_masked_secret(secret_list, mask_value, flag_masked_secret, mask_secrets, trunc_secrets, flag_trunc_secrets,
                           digits=SS_digits):
    for secret in secret_list:
        # secret = secret.data.item()
        trunc_secret, flag_trunc = truncate(secret, digits)
        # 转为整数
        trunc_secret = int(trunc_secret)
        masked_secret = trunc_secret + mask_value[0] - mask_value[1]
        if masked_secret < 0:
            flag = 1
            # 负数时取为正数
            masked_secret = -masked_secret
        else:
            flag = 0
        flag_masked_secret.append(flag)
        mask_secrets.append(masked_secret)
        trunc_secrets.append(trunc_secret)
        flag_trunc_secrets.append(flag_trunc)

    return mask_secrets, flag_masked_secret, trunc_secrets, flag_trunc_secrets


def truncate_secret_shamir(secret_list, mask_value, flag_masked_secret, mask_secrets, trunc_secrets, flag_trunc_secrets,
                           digits=SS_digits):
    for secret in secret_list:
        # secret = secret.data.item()
        trunc_secret, flag_trunc = truncate(secret, digits)
        # 转为整数
        trunc_secret = int(trunc_secret)
        masked_secret = trunc_secret + mask_value[0] - mask_value[1]
        if masked_secret < 0:
            flag = 1
            # 负数时取为正数
            masked_secret = -masked_secret
        else:
            flag = 0
        flag_masked_secret.append(flag)
        mask_secrets.append(masked_secret)
        trunc_secrets.append(trunc_secret)
        flag_trunc_secrets.append(flag_trunc)

    return mask_secrets, flag_masked_secret, trunc_secrets, flag_trunc_secrets


# NTT Based Secret Sharing
def NTT_secret_sharing(secrets, N, T, K, ORDER2, ORDER3, OMEGA2, OMEGA3, Q, mask_value, digits=SS_digits):
    # 判断传入secret_list是二维的还是一维list
    trunc_secrets = []
    flag_trunc_secrets = []
    # 对秘密进行加密
    mask_secrets = []
    # 记录掩码后的秘密的符号
    flag_masked_secret = []
    sub_shares = []
    original_shape = 0
    extend_secret_size = 0
    if secrets.cpu().ndim == 1:  # bias
        secret_list = secrets.cpu().numpy().tolist()
        mask_secrets, flag_masked_secret, trunc_secrets, \
        flag_trunc_secrets = truncate_masked_secret(secret_list, mask_value, flag_masked_secret, mask_secrets,
                                                    trunc_secrets, flag_trunc_secrets)
        # 获得秘密份额
        mask_secrets = [int(s) for s in mask_secrets]
        # 扩展秘密规模
        extend_mask_secrets = mask_secrets + [int(0)] * (K - len(mask_secrets))
        extend_secret_size = K - len(mask_secrets)
        sub_shares = share(extend_mask_secrets, N, T, K, ORDER2, ORDER3, OMEGA2, OMEGA3, Q)
    if secrets.cpu().ndim >= 2:  # weight
        # 记录原始secrets的shape并将secrets压缩成一维向量
        original_shape = secrets.cpu().shape
        secret_list = secrets.cpu().reshape(-1).numpy().tolist()
        mask_secrets, flag_masked_secret, trunc_secrets, \
        flag_trunc_secrets = truncate_masked_secret(secret_list, mask_value, flag_masked_secret, mask_secrets,
                                                    trunc_secrets, flag_trunc_secrets)
        # 获得秘密份额
        mask_secrets = [int(s) for s in mask_secrets]
        # 扩展秘密规模
        if len(mask_secrets) > K:
            for i in range(0, len(mask_secrets), K):
                batch_mask_secret = mask_secrets[i:i + K]
                while len(batch_mask_secret) < K:
                    extend_secret_size = K - len(batch_mask_secret)
                    batch_mask_secret.append(0)
                batch_sub_shares = share(batch_mask_secret, N, T, K, ORDER2, ORDER3, OMEGA2, OMEGA3, Q)
                sub_shares.append(batch_sub_shares)
        else:
            extend_mask_secrets = mask_secrets + [int(0)] * (K - len(mask_secrets))
            extend_secret_size = K - len(mask_secrets)
            sub_shares = share(extend_mask_secrets, N, T, K, ORDER2, ORDER3, OMEGA2, OMEGA3, Q)
    return sub_shares, flag_masked_secret, flag_trunc_secrets, mask_secrets, extend_secret_size, original_shape


def NTT_secret_reconstruct(sub_shares, N, T, K, ORDER2, ORDER3, OMEGA2, OMEGA3, Q):
    # 确保sub_shares是一维list
    rec_secrets = []
    if np.array(sub_shares).ndim == 1:  # bias
        # 恢复秘密
        rec_secrets = reconstruct(sub_shares, N, T, K, ORDER2, ORDER3, OMEGA2, OMEGA3, Q)
    elif np.array(sub_shares).ndim == 2:  # weight
        for share in sub_shares:
            tmp_rec_secrets = reconstruct(share, N, T, K, ORDER2, ORDER3, OMEGA2, OMEGA3, Q)
            rec_secrets.append(tmp_rec_secrets)
    return rec_secrets


# @jit(nopython=True)
def CRT_secret_share(secret_list, index_low, index_high, digits, t, n):
    """
    现阶段只能将Tensor转为float来处理,以适用于CRT
    :param secret_list: 参与客户端的秘密总数
    :param index_low: CRT秘密取值范围
    :param index_high: CRT--设秘密k的位数为B，则B/t<len(d)<b/(t-1)，即d值的长度在B/t与B/(t-1)之间，这样子选取d值，可以是最小的前t个数的乘积>k>最大的前t-1个数的乘积
    :param digits: 截断位数
    :param t: (t, n)门限秘密共享的t值
    :param n: (t, n)门限秘密共享的n值
    :return:
    """
    ringallreduce = Ring_Allreduce(n)
    # 定义TA随机选取整数A
    R = random.randint(math.pow(10, digits), math.pow(10, digits + 1))
    # 截断处理
    tmp_list = []
    flag_list = []
    for secret in secret_list:
        secret = secret.data.item()
        num, flag = truncate(secret, digits)
        tmp_list.append(num)
        flag_list.append(flag)
    secret_list = tmp_list
    secret_key, kR = secret_key_sharing(secret_list, index_low, index_high, t, n, R)
    # ringallreduce shared secret key pairs
    # start ringallreduce
    # client_dic = ringallreduce.generate_ring()
    # # start scatter-reduce
    # for iter in range(n - 1):
    #     ringallreduce.scatter_reduce(iter, param=secret_key, client_dic=client_dic)
    # # start allgather
    # for iter in range(n - 1):
    #     ringallreduce.allgather(iter, param=secret_key, client_dic=client_dic)
    # rec_secret_key = []
    # # 取出每个节点的子秘密对
    # for i in range(len(secret_key[0])):
    #     tmp = []
    #     for j in range(len(secret_key[0][0])):
    #         tmp.append(secret_key[i][j][(j - i + - 1 + n) % n])
    #     rec_secret_key.append(tmp)
    # 恢复秘密
    result = rec_secret(secret_key, t=t, n=n)
    # 消除掩码
    result = [res - kR[i] for i, res in enumerate(result)]
    # 去截断处理
    final_result = []
    for res, flag in zip(result, flag_list):
        final_result.append(rec_truncate(res, digits=SS_digits, flag=flag))
    return final_result


def FedAvg(w):
    FedAvg_start = time.time()
    w_avg = copy.deepcopy(w[0])
    for k in w_avg.keys():  # 每一层
        for i in range(1, len(w)):
            w_avg[k] += w[i][k]
        w_avg[k] = torch.div(w_avg[k], len(w))
    FedAvg_end = time.time()
    print('FedAvg running time: ', FedAvg_end - FedAvg_start)
    return w_avg


def NTT_secret_reconstruct(sub_shares, N, T, K, ORDER2, ORDER3, OMEGA2, OMEGA3, Q):
    # 确保sub_shares是一维list
    rec_secrets = []
    if np.array(sub_shares).ndim == 1:  # bias
        # 恢复秘密
        rec_secrets = reconstruct(sub_shares, N, T, K, ORDER2, ORDER3, OMEGA2, OMEGA3, Q)
    elif np.array(sub_shares).ndim == 2:  # weight
        for share in sub_shares:
            tmp_rec_secrets = reconstruct(share, N, T, K, ORDER2, ORDER3, OMEGA2, OMEGA3, Q)
            rec_secrets.append(tmp_rec_secrets)
    return rec_secrets

def max_power_of_2(n):
    """Calculate the maximum power of 2 less than or equal to n."""
    return 2 ** (n.bit_length() - 1)

# Based SA
def FedAvg_SA(w, idx_users, threshold, input_num, B):
    SA_start = time.time()
    w_avg = copy.deepcopy(w[0])
    # 简便起见idx_users取偶数，大于idx_users/2取负号，小于idx_users/2取正号
    half_idx = idx_users[len(idx_users) // 2]
    threshold = int(threshold)
    # 生成DH密钥协商算法安全参数
    q, g = find_prime_field(min_bitsize=4, order_divisor=2)
    # 生成所有客户端的公私钥对(sk, pk)
    sk_pk_pairs = {}
    for id in idx_users:
        sk_pk_pairs[id] = generate_keys(q, g)

    seed_clients = {}
    # 协商伪随机种子
    for j in idx_users:
        seed_j = calculate_shared_secret(sk_pk_pairs[idx_users[0]][0], sk_pk_pairs[j][1], prime=q)
        seed_clients[j] = seed_j
    # 生成随机自掩码
    seed_i = np.random.randint(1, q - 2)
    # 计算共享掩码值
    mask_positive = []
    mask_negative = []
    for i in idx_users:
        random.seed(seed_clients[i])
        mask_i = random.randint(1, q - 2)
        if i <= half_idx:
            mask_positive.append(mask_i)
        else:
            mask_negative.append(mask_i)
    # 不评估秘密共享时间，暂时不写共享自掩码和共享掩码的处理，需要评估就写评估n个客户端总数的值就可以
    # 仅评估使用秘密共享来切割自掩码和共享掩码时使用
    seed_i_shares = shamir_distribute_shares(seed_i, len(idx_users), threshold)
    # 直接生成正掩码和负掩码的秘密份额
    shares_mask_positive = [shamir_distribute_shares(s, len(idx_users), threshold) for s in mask_positive]
    shares_mask_negative = [shamir_distribute_shares(s, len(idx_users), threshold) for s in mask_negative]

    for k in tqdm(w_avg.keys(), desc="layer处理"):  # 每一层
        # 记录每个客户端每层梯度的子份额数，后续进行RA数据共享
        shares_client_all = []
        # 在ResNet18网络layer的k[-7:]== "tracked"时直接聚合
        if k[-7:] == 'tracked':  # 检查字符串k的后7位是否等于'tracked'
            for i in range(1, len(w)):
                w_avg[k] += w[i][k]
        else:
            for client in tqdm(range(1, len(w)), desc="client处理"):  # 每一个节点
                random_select_params = []
                # w[i][k]表示第i个节点的第i层数据
                # 对梯度掩码
                plain_gradients = w[client][k].cpu().numpy()
                # 生成同维度的共享掩码
                positive_mask_vec = np.full(plain_gradients.shape, sum(mask_positive))
                negative_mask_vec = np.full(plain_gradients.shape, sum(mask_negative))
                # 掩码处理
                masked_gradients = plain_gradients + positive_mask_vec - negative_mask_vec

                # 恢复掩码
                rec_mask_positive = []
                rec_mask_negative = []
                for shares in shares_mask_positive:
                    collected_shares = np.random.choice(shares, threshold, replace=False)
                    rec_mask = shamir_reconstruct_secret(collected_shares, threshold)
                    rec_mask_positive.append(rec_mask)
                for shares in shares_mask_negative:
                    collected_shares = np.random.choice(shares, threshold, replace=False)
                    rec_mask = shamir_reconstruct_secret(collected_shares, threshold)
                    rec_mask_negative.append(rec_mask)
                rec_positive_mask_vec = np.full(plain_gradients.shape, sum(rec_mask_positive))
                rec_negative_mask_vec = np.full(plain_gradients.shape, sum(rec_mask_negative))
                # 从每层参数中随机选取32个参数来验证
                # gradients_flatten = plain_gradients.flatten()
                # print(gradients_flatten)
                # random_select_params = np.random.choice(gradients_flatten, input_num, replace=False)
                # vec_commitment, g, h, gs, hs, u, proof, comm_time, proof_time = proof_gen(random_select_params, B)
                # result, verify_time = proof_verify(vec_commitment, g, h, gs, hs, u, proof)
                # 去掩码
                unmasked_gradients = masked_gradients - rec_positive_mask_vec + rec_negative_mask_vec
                w_avg[k] += torch.Tensor(unmasked_gradients).cuda()
        w_avg[k] = torch.div(w_avg[k], len(w))
    SA_end = time.time()
    print('SA running time: ', SA_end - SA_start)
    return w_avg


def CRT_FedAvg(w):
    w_avg = copy.deepcopy(w[0])
    # record the flag of num
    flag_w = []
    for i in range(len(w)):
        tmp_row = []
        for j in w[0].keys():
            tmp = np.where(w[i][j].numpy() > 0, w[i][j].numpy(), 0)
            tmp_row.append(tmp)
        flag_w.append(tmp_row)
    for layer in w_avg.keys():
        w_avg[layer] = CrtTensor(np.abs(np.trunc(pow(10, 5) * w_avg[layer].numpy()))).parts[0]
        for node in range(1, len(w)):
            # trans
            w[node][layer] = CrtTensor(np.abs(np.trunc(pow(10, 5) * w[node][layer].numpy()))).parts[0]
            w_avg[layer] = w_avg[layer] + w[node][layer]
        w_avg[layer] = torch.Tensor(w_avg[layer])
        w_avg[layer] = torch.div(w_avg[layer], len(w))
    # rec trunc
    for i, layer in enumerate(w_avg.keys()):
        if i % 2 == 0:
            for j in range(len(w_avg[layer])):
                for k in range(len(w_avg[layer][j])):
                    # print(flag_w[0][i][j][k])
                    if flag_w[0][i][j][k] == 0:
                        # print(w_avg[layer][j][k])
                        w_avg[layer][j][k] = (-1 * w_avg[layer][j][k]) / pow(10, 5)
                    else:
                        # print(w_avg[layer][j][k])
                        w_avg[layer][j][k] /= pow(10, 5)
            # for symbol_array, num_array in zip(flag_w[0][i], w_avg[layer]):
            #     for symbol, num in zip(symbol_array, num_array):
            #         if symbol == 0:
            #             num = (-1 * num) / pow(10, 5)
            #             w_avg[layer]
            #         else:
            #             num /= pow(10, 5)
        else:
            for j in range(len(w_avg[layer])):
                if flag_w[0][i][j] == 0:
                    w_avg[layer][j] = (-1 * w_avg[layer][j]) / pow(10, 5)
                else:
                    w_avg[layer][j] /= pow(10, 5)
            # for symbol, num in zip(flag_w[0][i], w_avg[layer]):
            #     if symbol == 0:
            #         num = (-1 * num) / pow(10, 5)
            #     else:
            #         num /= pow(10, 5)
    return w_avg


def NTT_FedAvg(w):
    w_avg = copy.deepcopy(w[0])
    # 生成NTT所需参数

    ORDER2 = 1024
    ORDER3 = 2187
    N = ORDER3 - 1
    T = 23
    K = ORDER2 - T - 1
    # 生成NTT_share所需参数
    Q, OMEGA2, OMEGA3 = generate_parameters_(16, K, T, N)
    # 生成DH密钥协商算法安全参数
    q, g = find_prime_field(min_bitsize=16, order_divisor=2)
    # 将N个客户端放在生成的逻辑环中
    RA = Ring_Allreduce(N)
    client_dic = RA.generate_ring()
    # 与左邻、右邻客户端协商密钥(伪随机函数种子)
    sk_clients = []
    shared_sk_left = [0]
    for client_i in range(N):
        # 生成客户端公私钥
        sk_i, pk_i = generate_keys(q, g)
        # 右邻客户端生成公私钥对并协商密钥
        sk_i_right, pk_i_right = generate_keys(q, g)
        shared_sk_right = calculate_shared_secret(private_key=sk_i_right, other_public_key=pk_i, prime=q)
        sk_clients.append([shared_sk_left[client_i], shared_sk_right])
        shared_sk_left.append(shared_sk_right)

    sk_clients[0][0] = shared_sk_right
    # 生成随机掩码
    mask_value = []
    for idx in range(N):
        # 生成掩码并记录
        random.seed(sk_clients[idx][0])
        mask_left = random.randint(1, q - 2)
        random.seed(sk_clients[idx][1])
        mask_right = random.randint(1, q - 2)
        mask_value.append([mask_left, mask_right])
    for k in tqdm(w_avg.keys(), desc="layer处理"):  # 每一层
        # 记录每个客户端每层梯度的子份额数，后续进行RA数据共享
        shares_client_all = []
        # 在ResNet18网络layer的k[-7:]== "tracked"时直接聚合
        if k[-7:] == 'tracked':  # 检查字符串k的后7位是否等于'tracked'
            for i in range(1, len(w)):
                w_avg[k] += w[i][k]
        else:
            for client in tqdm(range(1, len(w)), desc="client处理"):  # 每一个节点
                # w[i][k]表示第i个节点的第i层数据
                # flag_list是记录传入秘密的截断处理值
                # flag_masked_secret是记录掩码后出现负数时截断处理的值
                client_w_shares, flag_masked_secret, flag_list, \
                mask_secrets, extend_secret_size, original_shape = NTT_secret_sharing(
                    secrets=w[client][k], N=N, T=T, K=K, ORDER2=ORDER2, ORDER3=ORDER3, OMEGA2=OMEGA2,
                    OMEGA3=OMEGA3, Q=Q, mask_value=mask_value[client])
                shares_client_all.append(client_w_shares)
                # 恢复秘密
                rec_secrets = NTT_secret_reconstruct(client_w_shares, N, T, K, ORDER2, ORDER3, OMEGA2, OMEGA3, Q)
                # 这里是正确恢复的

                final_result = []
                if w[client][k].ndim < 2:  # bias
                    # 去除扩充的0
                    rec_secrets = rec_secrets[:len(rec_secrets) - extend_secret_size]
                    # 恢复秘密之后还原原始值
                    for i, (flag, value) in enumerate(zip(flag_masked_secret, rec_secrets)):
                        if flag == 1:
                            rec_secrets[i] = -value
                    # 消除掩码 第一个不同是因为一开始生成的左掩码和最后覆盖的左掩码不同
                    for i, value in enumerate(rec_secrets):
                        rec_secrets[i] = value - mask_value[client][0] + mask_value[client][1]
                    # 去截断处理
                    for res, flag in zip(rec_secrets, flag_list):
                        final_result.append(rec_truncate(res, digits=SS_digits, flag=flag))
                else:  # conv.weight
                    # 确保恢复的秘密是一维的
                    rec_secrets = np.array(rec_secrets).reshape(-1).tolist()
                    # 去除扩充的0
                    rec_secrets = rec_secrets[:len(rec_secrets) - extend_secret_size]
                    # 恢复秘密之后还原原始值
                    for i, (flag, value) in enumerate(zip(flag_masked_secret, rec_secrets)):
                        if flag == 1:
                            rec_secrets[i] = -value
                    # 消除掩码 第一个不同是因为一开始生成的左掩码和最后覆盖的左掩码不同

                    for i, value in enumerate(rec_secrets):
                        rec_secrets[i] = value - mask_value[client][0] + mask_value[client][1]

                    # 去截断处理
                    for res, flag in zip(rec_secrets, flag_list):
                        final_result.append(rec_truncate(res, digits=SS_digits, flag=flag))
                    # 秘密恢复为原始形状
                    final_result = np.array(final_result).reshape(original_shape)
                view_client_w = w[client][k].cpu().numpy()
                view_final_rec = np.array(final_result)
                w_avg[k] += torch.Tensor(final_result).cuda()
        w_avg[k] = torch.div(w_avg[k], len(w))
        # Ring-Allreduce 数据共享
        # 调整数据以便共享所有客户端数据
        # shares_rows_all = []
        # for i in range(len(shares_client_all[0])):
        #     tmp_row_clients = []
        #     for j in range(len(shares_client_all)):
        #         tmp_row_clients.append(shares_client_all[j][i])
        #     shares_rows_all.append(tmp_row_clients)
        # # start scatter-reduce
        # for i in range(len(shares_rows_all)):
        #     for iter in range(N - 1):
        #         # 目前只测试了10个客户端，没测试2187个客户端，所以共享客户端对应不上，所以先隐藏
        #         RA.scatter_reduce(iter, param=shares_rows_all[i], client_dic=client_dic)
        # # # start allgather
        # for i in range(len(shares_rows_all)):
        #     for iter in range(N - 1):
        #         RA.allgather(iter, param=shares_rows_all[i], client_dic=client_dic)
        # # 取出每个节点的子秘密对
        # for i in range(len(client_w_shares[0])):
        #     tmp = []
        #     for j in range(len(client_w_shares[0][0])):
        #         tmp.append(client_w_shares[i][j][(j - i + - 1 + N) % N])
        #     rec_secret_key.append(tmp)
    return w_avg


# Based Shamir secret sharing
def SS_FedAvg(w):
    w_avg = copy.deepcopy(w[0])
    for k in tqdm(w_avg.keys(), desc="layer处理"):  # 每一层
        # 在ResNet18网络layer的k[-7:]== "tracked"时直接聚合
        if k[-7:] == 'tracked':  # 检查字符串k的后7位是否等于'tracked'
            for i in range(1, len(w)):
                w_avg[k] += w[i][k]
        else:
            for i in tqdm(range(1, len(w)), desc="client处理"):
                # 先记录每层的形状
                original_shape = w[i][k].cpu().shape
                # 将原始tensor转为list
                w_list = w[i][k].cpu().reshape(-1).numpy().tolist()
                # 截断处理
                trunc_secrets = []
                flag_trunc_secrets = []
                factor_list = []
                for i, secret in enumerate(w_list):
                    trunc_secret, flag_trunc = truncate(secret, digits=SS_digits)
                    if trunc_secret >= 256:
                        factor = trunc_secret // 256
                        trunc_secret = trunc_secret % 256
                        factor_list.append((i, factor))
                    trunc_secret = int(trunc_secret)
                    # 省略mask处理
                    trunc_secrets.append(trunc_secret)
                    flag_trunc_secrets.append(flag_trunc)
                # shamir secret sharing
                share1, share2, share3, share4 = generate_shares(trunc_secrets, random.randrange(255))
                # 随机选择2份恢复
                rec_secrets = re_construct(share1, share4)
                #
                for rec in factor_list:
                    rec_secrets[rec[0]] = rec_secrets[rec[0]] + 256 * rec[1]
                # 去截断处理
                final_secrets = []
                for secret, flag in zip(rec_secrets, flag_trunc_secrets):
                    final_secrets.append(rec_truncate(secret, flag=flag, digits=SS_digits))
                # 恢复原来形状
                final_secrets = np.array(final_secrets).reshape(original_shape)

                w_avg[k] += torch.Tensor(final_secrets).cuda()
        w_avg[k] = torch.div(w_avg[k], len(w))
    return w_avg


# @jit
# 环状结构传输
def FedAvgRec(w, index_low, index_high, digit, t, n):
    start = time.time()
    w_avg = copy.deepcopy(w[0])
    for k in w_avg.keys():  # 每一层
        for i in range(1, len(w)):
            rec_params_weight = []
            row_list = []
            if k[-6:] == 'weight':
                # 对weight处理
                for row in range(w[i][k].shape[0]):
                    row_list = []
                    for col in range(w[i][k].shape[1]):
                        tmp_secret_list = [w[(i + _) % n][k][row][col] for _ in range(n)]
                        final_result = CRT_secret_share(tmp_secret_list, index_low=index_low, index_high=index_high,
                                                        digits=SS_digits, t=t, n=n)
                        row_list.append(np.mean(final_result))
                    rec_params_weight.append(row_list)
                rec_params_weight = torch.Tensor(rec_params_weight)
                w_avg[k] = rec_params_weight
            rec_params_bias = []
            if k[-4:] == 'bias':
                for row in range(w[i][k].shape[0]):
                    tmp_secret_list = [w[(i + _) % 5][k][row] for _ in range(n)]
                    final_result = CRT_secret_share(tmp_secret_list, index_low=index_low, index_high=index_high,
                                                    digits=SS_digits, t=t, n=n)
                    rec_params_bias.append(np.mean(final_result))
                rec_params_bias = torch.Tensor(rec_params_bias)
                w_avg[k] = rec_params_bias
    print(time.time() - start)
    return w_avg


"""
Byzantine-robust
"""


def byzantine_robust_agg(args, w_locals, w_global, all_local_updates, gamma, method='based_KL'):
    w_avg = copy.deepcopy(w_locals[0])
    device = getattr(args, 'device', torch.device('cpu'))

    if method == 'TM':
        for k in w_avg.keys():
            layer_clients = [w_locals[c][k] for c in range(len(w_locals))]
            w_avg[k] = trimmed_mean(layer_clients)

    elif method == 'krum':
        for k in w_avg.keys():
            krum_scores = []
            for i in range(len(w_locals)):
                score = krum(idx=i, key=k, local_param=w_locals[i][k], neighbor_param=all_local_updates, f=0)
                krum_scores.append(score.cpu())
            scores_tensor, indices = torch.Tensor(np.array(krum_scores)).sort()
            w_avg[k] = (w_locals[indices[0]][k] + w_locals[indices[1]][k]) / 2.0

    elif method in ('based_KL', 'based_KL_local', 'KL'):
        # 超参
        alpha_ref   = getattr(args, 'alpha_ref', 0.5)
        temperature = getattr(args, 'kl_temp', 1.0)
        kl_thresh   = getattr(args, 'kl_thresh', None)
        min_weight  = 1e-8

        thetas = []
        for i in range(len(w_locals)):
            # 该客户端上一轮本地
            w_local_tm1 = None
            if all_local_updates is not None and len(all_local_updates[i]) >= 2:
                w_local_tm1 = all_local_updates[i][-2]

            # 注意：不要对 list / None 调 .to()；compute_local_weight_by_kl 内部已做对齐
            theta_i, _kl = compute_local_weight_by_kl(
                w_local_t   = w_locals[i],
                w_global_t  = w_global,
                w_global_tm1= None,            # 如果你外层有上一轮全局，传进来即可
                w_local_tm1 = w_local_tm1,
                alpha_ref   = alpha_ref,
                temperature = temperature,
                kl_thresh   = kl_thresh,
            )
            thetas.append(max(theta_i, min_weight))

        denom = sum(thetas)
        if denom <= 0:
            # 兜底：全 1 权重
            thetas = [1.0 for _ in thetas]
            denom = len(thetas)

        # 分子/分母式加权聚合
        for k in w_avg.keys():
            acc = torch.zeros_like(w_avg[k], dtype=torch.float32, device=w_avg[k].device)
            for i, theta in enumerate(thetas):
                # 确保张量在同一 device
                acc += float(theta) * w_locals[i][k].to(acc.device, dtype=acc.dtype)
            w_avg[k] = acc / float(denom)

    else:
        drop_top_q = min(0.4, max(0.0, float(gamma)))
        temperature = 1.0
        norm_clip = True
        w_avg = based_KL_centralized(
            w_locals=w_locals,
            w_global=w_global,
            drop_top_q=drop_top_q,
            temperature=temperature,
            norm_clip=norm_clip
        )

    return w_avg

