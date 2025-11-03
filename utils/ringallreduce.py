#!/usr/bin/env python
# -*- coding: UTF-8 -*-
'''
@Project ：Gossip-Learning-master 
@File ：test.py
@Author ：Wshuai
@Date ：2021/12/29 9:44 
'''
import numpy as np


class Ring_Allreduce():
    def __init__(self, size):
        self.size = size
        self.message = []

    def generate_ring(self):
        """
        It will generate the ring relationship.
        :param number of nodes
        :return dictionary for relationship of each node
        """
        device_client_dic = {}

        for n in range(self.size):
            next_node = (n + 1) % self.size
            last_node = n - 1

            if last_node == - 1:
                last_node = self.size - 1
                device_client_dic[n] = [last_node, next_node]
                continue

            device_client_dic[n] = [last_node, next_node]

        return device_client_dic

    def scatter_reduce(self, iter, param, client_dic):
        temp_send = []
        temp_recv = []
        segment_send = []
        segment_recv = []
        for rank in range(self.size):
            # 发送和接收的块编号
            send_chunk = (rank - iter + self.size) % self.size
            recv_chunk = (rank - iter - 1 + self.size) % self.size

            # 发送和接收的块数据
            segment_send.append(param[rank][send_chunk])
            segment_recv.append(param[rank][recv_chunk])

            # 更新节点数据, 尾部增加
            param[rank][recv_chunk] += param[client_dic[rank][0]][recv_chunk]

            # 记录本轮迭代各节点发送和接收块的编号
            temp_send.append(send_chunk)
            temp_recv.append(recv_chunk)
        return param

    def allgather(self, iter, param, client_dic):
        temp_send = []
        temp_recv = []
        segment_send = []
        segment_recv = []
        for rank in range(self.size):
            # 发送和接收的块编号
            send_chunk = (rank - iter + 1 + self.size) % self.size
            recv_chunk = (rank - iter + self.size) % self.size

            # 发送和接收的块数据
            segment_send.append(param[rank][send_chunk])
            segment_recv.append(param[rank][recv_chunk])

            # 更新节点数据, 赋值覆盖
            param[rank][recv_chunk] = param[client_dic[rank][0]][recv_chunk]

            # 记录本轮迭代各节点发送和接收块的编号
            temp_send.append(send_chunk)
            temp_recv.append(recv_chunk)
        return param

#
ringallreduce = Ring_Allreduce(10)

# device_client_dic = ringallreduce.generate_ring()
#
# param1 = [['a0', 'b0', 'c0', 'd0', 'e0', 'f0', 'g0', 'h0', 'i0', 'j0'],
#           ['a1', 'b1', 'c1', 'd1', 'e1', 'f1', 'g1', 'h1', 'i1', 'j1'],
#           ['a2', 'b2', 'c2', 'd2', 'e2', 'f2', 'g2', 'h2', 'i2', 'j2'],
#           ['a3', 'b3', 'c3', 'd3', 'e3', 'f3', 'g3', 'h3', 'i3', 'j3'],
#           ['a4', 'b4', 'c4', 'd4', 'e4', 'f4', 'g4', 'h4', 'i4', 'j4'],
#           ['a5', 'b5', 'c5', 'd5', 'e5', 'f5', 'g5', 'h5', 'i5', 'j5'],
#           ['a6', 'b6', 'c6', 'd6', 'e6', 'f6', 'g6', 'h6', 'i6', 'j6'],
#           ['a7', 'b7', 'c7', 'd7', 'e7', 'f7', 'g7', 'h7', 'i7', 'j7'],
#           ['a8', 'b8', 'c8', 'd8', 'e8', 'f8', 'g8', 'h8', 'i8', 'j8'],
#           ['a9', 'b9', 'c9', 'd9', 'e9', 'f9', 'g9', 'h9', 'i9', 'j9']]
# for i in range(9):
#     param = ringallreduce.scatter_reduce(i, param1, device_client_dic)
#
# print(param1)
#
# for i in range(9):
#     param = ringallreduce.allgather(i, param1, device_client_dic)
#
# print(param1)
