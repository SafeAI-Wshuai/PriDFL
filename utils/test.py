import random
import math
import time
import sys
from utils.CRT import CRT
from utils.ringallreduce import Ring_Allreduce


def truncate(num, digits):
    # 取小数点后digits位数
    num = round(num, digits)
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


def CRT_secret_share(secret_list, index_low, index_high, digits, t, n):
    ringallreduce = Ring_Allreduce(n)
    # 定义TA随机选取整数A
    R = random.randint(math.pow(10, digits), math.pow(10, digits + 1))
    # 截断处理
    tmp_list = []
    flag_list = []
    for secret in secret_list:
        num, flag = truncate(secret, digits)
        tmp_list.append(num)
        flag_list.append(flag)
    secret_list = tmp_list
    secret_key, kR = secret_key_sharing(secret_list, index_low, index_high, t, n, R)
    # ringallreduce shared secret key pairs
    # start ringallreduce
    client_dic = ringallreduce.generate_ring()
    # start scatter-reduce
    for iter in range(n - 1):
        ringallreduce.scatter_reduce(iter, param=secret_key, client_dic=client_dic)
    # start allgather
    for iter in range(n - 1):
        ringallreduce.allgather(iter, param=secret_key, client_dic=client_dic)
    rec_secret_key = []
    # 取出每个节点的子秘密对
    for i in range(len(secret_key[0])):
        tmp = []
        for j in range(len(secret_key[0][0])):
            tmp.append(secret_key[i][j][(j - i + - 1 + n) % n])
        rec_secret_key.append(tmp)
    # 恢复秘密
    result = rec_secret(rec_secret_key, t=t, n=n)
    # 消除掩码
    result = [res - kR[i] for i, res in enumerate(result)]
    # 去截断处理
    final_result = []
    for res, flag in zip(result, flag_list):
        final_result.append(rec_truncate(res, digits=digits, flag=flag))
    return final_result

# start = time.time()
# CRT_secret_share([0.22342, 1.23454, -3.24556, -8.78678, 2.65795], index_low=2, index_high=3, digits=5, t=4, n=5)
# print(time.time() - start)
# a = [[0.22342, 0.34565, 0.35461], [1.23454], [-3.24556],
#      [-8.78678], [2.65795], [1.3642], [1.346], [2.3546], [1.34578], [1.354862]]
# print(sys.getsizeof(a))