#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6

import argparse

def args_parser():
    parser = argparse.ArgumentParser()
    # federated arguments
    parser.add_argument('--epochs', type=int, default=100, help="rounds of training")
    parser.add_argument('--num_users', type=int, default=10, help="number of users: K")
    parser.add_argument('--frac', type=float, default=0.3, help="the fraction of clients: C")
    parser.add_argument('--local_ep', type=int, default=2, help="the number of local epochs: E")
    parser.add_argument('--local_bs', type=int, default=128, help="local batch size: B")
    parser.add_argument('--bs', type=int, default=128, help="test batch size")
    parser.add_argument('--lr', type=float, default=0.002, help="learning rate")
    parser.add_argument('--momentum', type=float, default=0.9, help="SGD momentum (default: 0.5)")
    parser.add_argument('--split', type=str, default='user', help="train-test split type, user or sample")
    parser.add_argument('--local_dataset_splits', type=int, default=2, help="split the local dataset")
    parser.add_argument('--threshold', type=int, default=0.2, help="secret sharing threshold")

    # model arguments
    parser.add_argument('--model', type=str, default='LeNet5', help='model name')
    parser.add_argument('--kernel_num', type=int, default=9, help='number of each kind of kernel')
    parser.add_argument('--kernel_sizes', type=str, default='3,4,5',
                        help='comma-separated kernel size to use for convolution')
    parser.add_argument('--norm', type=str, default='batch_norm', help="batch_norm, layer_norm, or None")
    parser.add_argument('--num_filters', type=int, default=32, help="number of filters for conv nets")
    parser.add_argument('--max_pool', type=str, default='True',
                        help="Whether use max pooling rather than  strided convolutions")
    parser.add_argument('--vgg_name', type=str, default='VGG16', help='VGG16 model')
    parser.add_argument('--gpu', type=int, default=0, help='GPU index; use -1 for CPU')
    # other arguments
    parser.add_argument('--dataset', type=str, default='mnist', help="name of dataset")
    parser.add_argument('--byzantine', type=str, default='KL', help="Byzantine aggregation methods, such as KL, TM, and krum")
    parser.add_argument('--poisoning', type=float, default=0.1, help='percentage of poisoning')
    parser.add_argument('--enable_label_flip', action='store_true', default=True,
                        help='Enable label flipping attack during local training for malicious clients.')
    parser.add_argument('--poison_type', type=str, default="signflip_sparse",
                        choices=[None, 'signflip_full', 'signflip_sparse', 'sign_camouflage', 'neg_align',
                                 'model_replacement'],
                        help='Post-training sign-based or model-replacement poisoning for malicious clients.')
    # MR 相关超参
    parser.add_argument('--mr_scale', type=float, default=None,
                        help="Scaling λ for model-replacement; default auto = m_in_round / (avg theta factor).")
    parser.add_argument('--mr_use_target', action='store_true',
                        help="If set, replace towards provided target weights args.w_target; else scale own update.")
    parser.add_argument('--topology', type=str, default='random',
                        choices=['random', 'all', 'ring', 'star'],
                        help="Client selection topology per round: random | fully_connected (all) | ring | star")

    # 下面这些是符号投毒可选超参（按需保留）
    parser.add_argument('--sf_topk', type=float, default=0.2)
    parser.add_argument('--sf_scale', type=float, default=1.0)
    parser.add_argument('--sc_budget', type=float, default=0.1)
    parser.add_argument('--na_lam', type=float, default=1.0)
    parser.add_argument('--na_eps', type=float, default=0.0)
    # store_true就代表一旦有这个参数，做出动作“将其值标为True”，也就是没有时，默认状态下其值为False.反之亦然，store_false也就是默认为True，一旦命令中有此参数，其值则变为False.
    parser.add_argument('--iid', action='store_false', help='whether i.i.d or not')
    # shakespeare数据集
    parser.add_argument('--shakespeare_iid', default=True, help='whether shakespeare i.i.d or not')

    parser.add_argument('--num_classes', type=int, default=10, help="number of classes")
    parser.add_argument('--num_channels', type=int, default=3, help="number of channels of imges")
    parser.add_argument('--stopping_rounds', type=int, default=10, help='rounds of early stopping')
    parser.add_argument('--verbose', action='store_true', default=True, help='verbose print')
    parser.add_argument('--seed', type=int, default=9, help='random seed (default: 1)')
    parser.add_argument('--all_clients', action='store_true', help='aggregation over all clients')
    args = parser.parse_args()
    return args
