#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6
import os
import shutil

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from utils.shakespeare_process import ShakeSpeare

torch.cuda.empty_cache()
os.environ['CUDA_VISIBLE_DEVICES'] = '6'
from tqdm import tqdm
from torchvision.transforms import RandomErasing


import matplotlib
from skimage import io

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import copy
import numpy as np
from torchvision import datasets, transforms
import torch
import time
from utils.sampling import mnist_iid, mnist_noniid, cifar_iid
from utils.options import args_parser
from models.Update import LocalUpdate
from models.Nets import MLP, LeNet5, CNNCifar, VGG, ResNet18, ResNet34, StackedLSTM, ResNet50
from models.Fed import FedAvg, FedAvgRec, CRT_FedAvg, NTT_FedAvg, SS_FedAvg, byzantine_robust_agg, FedAvg_SA
from models.test import test_img
from data.tiny_imagenet_load import TinyImageNet_load


if __name__ == '__main__':
    # parse args
    args = args_parser()
    def resolve_device_from_gpu_arg(gpu_idx: int) -> torch.device:
        if gpu_idx is None or gpu_idx < 0:
            return torch.device('cpu')
        if torch.cuda.is_available():
            if gpu_idx < torch.cuda.device_count():
                torch.cuda.set_device(gpu_idx)  # 可选
                return torch.device(f'cuda:{gpu_idx}')
            else:
                print(f"[warn] --gpu={gpu_idx} out of range (0..{torch.cuda.device_count() - 1}); fallback to cuda:0")
                torch.cuda.set_device(0)
                return torch.device('cuda:0')
        print("[warn] CUDA not available; fallback to CPU")
        return torch.device('cpu')


    def select_participants(num_users: int, m: int, topology: str):
        """Return np.array of client indices for this round under a given topology."""
        m = max(1, min(m, num_users))
        if topology == 'fully_connected':
            # 全连通：这一轮所有客户端都参与
            return np.arange(num_users, dtype=int)

        if topology == 'ring':
            # 环形：从一个起点开始，沿环取连续 m 个
            start = np.random.randint(0, num_users)
            return np.array([(start + i) % num_users for i in range(m)], dtype=int)

        if topology == 'star':
            # 星形：随机一个中心 + 随机选 m-1 个辐条
            center = np.random.randint(0, num_users)
            pool = np.delete(np.arange(num_users), center)
            k = max(0, m - 1)
            spokes = np.random.choice(pool, size=k, replace=False) if k > 0 else np.array([], dtype=int)
            return np.concatenate(([center], spokes)).astype(int)

        # 默认：随机抽样
        return np.random.choice(np.arange(num_users), size=m, replace=False).astype(int)

    args.device = resolve_device_from_gpu_arg(getattr(args, 'gpu', -1))
    print("Using device:", args.device)

    # load dataset and split users
    if args.dataset == 'mnist':
        trans_mnist = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
        dataset_train = datasets.MNIST('./data/', train=True, download=False, transform=trans_mnist)
        dataset_test = datasets.MNIST('./data/', train=False, download=False, transform=trans_mnist)
        # dataset_test1 = datasets.MNIST('./data/', train=False,)
        # sample users
        if args.iid:
            dict_users = mnist_iid(dataset_train, args.num_users)
        else:
            dict_users = mnist_noniid(dataset_train, args.num_users)
    elif args.dataset == 'cifar':
        trans_cifar = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        dataset_train = datasets.CIFAR10('./data/cifar', train=True, download=False, transform=trans_cifar)
        dataset_test = datasets.CIFAR10('./data/cifar', train=False, download=False, transform=trans_cifar)
        if args.iid:
            dict_users = cifar_iid(dataset_train, args.num_users)
        else:
            exit('Error: only consider IID setting in CIFAR10')
    elif args.dataset == 'tiny_imagenet':
        # Tiny-ImageNet-200 transform
        trans_tiny_imagenet = transforms.Compose([
            transforms.Resize((64, 64)), # Resize images to 64x64
            # transforms.Lambda(lambda x: x.convert("RGB")),
            transforms.RandomHorizontalFlip(),  # 随机水平翻转
            transforms.RandomRotation(15),  # 随机旋转
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),  # 调整颜色
            transforms.RandomResizedCrop((64, 64), scale=(0.8, 1.0)),  # 随机裁剪
            transforms.ToTensor(),
            # transforms.RandomErasing(p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3)),
            transforms.Normalize((0.4802, 0.4481, 0.3975), (0.2770, 0.2691, 0.2821)) # Normalize
        ])
        # Load datasets
        train_dir = './data/tiny-imagenet-200/train'
        val_dir = './data/tiny-imagenet-200/'
        dataset_train = ImageFolder(train_dir, transform=trans_tiny_imagenet)
        dataset_test = TinyImageNet_load(val_dir, train=False, transform=trans_tiny_imagenet)
        # Create data loaders
        train_loader = DataLoader(dataset_train, batch_size=64, shuffle=True)
        test_loader = DataLoader(dataset_test, batch_size=64, shuffle=False)

    elif args.dataset == 'shakespeare':
        dataset_train = ShakeSpeare(train=True, dic_users=args.num_users, train_data_file='./data/shakespeare/train',
                                    test_data_file='./data/shakespeare/test')
        dataset_test = ShakeSpeare(train=False, dic_users=args.num_users, train_data_file='./data/shakespeare/train',
                                    test_data_file='./data/shakespeare/test')
    else:
        exit('Error: unrecognized dataset')
    img_size = dataset_train[0][0].shape

    # build model
    if args.model == 'cnn' and args.dataset == 'cifar':
        net_glob = CNNCifar(args=args)
    # 采用LeNet5训练mnist数据集
    elif args.model == 'LeNet5' and args.dataset == 'mnist':
        net_glob = LeNet5()
    # 采用ResNet18训练cifar10数据集
    elif args.model == 'ResNet18' and args.dataset == 'cifar':
        net_glob = ResNet18()
    elif args.model == 'ResNet34' and args.dataset == 'tiny_imagenet':
        net_glob = ResNet34()
        net_glob = torch.nn.DataParallel(net_glob)
    elif args.model == 'ResNet50' and args.dataset == 'tiny_imagenet':
        net_glob = ResNet50()
        net_glob = torch.nn.DataParallel(net_glob)
    elif args.model == 'StackedLSTM' and args.dataset == 'shakespeare':
        # 模型参数
        num_classes = 90  # 字符集大小
        embedding_size = 256  # 嵌入维度
        num_embeddings = 90  # 字符集大小
        hidden_size = 512  # LSTM 隐藏层大小
        dropout = 0.5  # Dropout 比例
        num_layers = 2  # LSTM 层数
        is_seq2seq = False  # 是否为序列到序列任务
        net_glob = StackedLSTM(num_classes=num_classes, embedding_size=embedding_size, num_embeddings=num_embeddings,
                               hidden_size=hidden_size, dropout=dropout, num_layers=num_layers, is_seq2seq=is_seq2seq).cuda()
        # net_glob = torch.nn.DataParallel(net_glob)
    else:
        exit('Error: unrecognized model')
    print(net_glob)
    net_glob = net_glob.to(args.device)
    net_glob.train()

    # copy weights
    w_glob = net_glob.state_dict()

    # training
    loss_train = []
    cv_loss, cv_acc = [], []
    val_loss_pre, counter = 0, 0
    val_acc_list = []
    runtime_list = []

    if args.all_clients:
        print("Aggregation over all clients")
        w_locals = [w_glob for i in range(args.num_users)]
    for iter in tqdm(range(args.epochs), desc="FL epoch"):
        start_time = time.time()
        loss_locals = []
        if not args.all_clients:
            w_locals = []
        m = max(int(args.frac * args.num_users), 1)
        # Log all local client local update parameters
        all_local_updates = []
        # 计算本轮计划参与数（fraction），并按拓扑选人
        m = max(int(args.frac * args.num_users), 1)
        idxs_users = select_participants(args.num_users, m, getattr(args, 'topology', 'random'))

        # fully_connected 拓扑时，m 会被覆盖为全部
        args.m_in_round = len(idxs_users)  # 给 MR 攻击等用作 λ 的默认

        # 记录本地训练时间
        all_local_train_time = []
        # 选择恶意节点
        malicious_users = np.random.choice(idxs_users, int(args.poisoning * len(idxs_users)), replace=False)
        for idx in tqdm(idxs_users, desc="client local train"):
            local = LocalUpdate(args=args, dataset=dataset_train, test_dataset=dataset_test, idxs=idx,
                                malicious_users=malicious_users)
            local_train_time_start = time.time()
            w, loss, local_updated_model = local.train(net=copy.deepcopy(net_glob).to(args.device))
            local_train_time_end = time.time()
            print('Client {}, local train time {}'.format(idx, (local_train_time_end - local_train_time_start)))
            all_local_train_time.append(local_train_time_end - local_train_time_start)
            all_local_updates.append(local_updated_model)
            if args.all_clients:  # 该客户机已经训练了一个epoch用当前epoch权重覆盖上一epoch
                w_locals[idx] = copy.deepcopy(w)
            else:
                w_locals.append(copy.deepcopy(w))
            loss_locals.append(copy.deepcopy(loss))

        # update global weights
        # 正常聚合
        # w_glob = FedAvg(w_locals)
        """
            SA based FedAVG           
        """
        # w_glob = FedAvg_SA(w_locals, idxs_users, threshold=args.threshold*len(idxs_users), input_num=4, B=2)
        # 环状聚合
        # w_glob = FedAvgRec(w_locals, index_low=2, index_high=3, digit=5, t=7, n=10)
        """
            NTT based FedAVG
        """
        # w_glob = NTT_FedAvg(w_locals)
        """
            Shamir secret sharing
        """
        # SecAgg_start = time.time()
        # w_glob = SS_FedAvg(w_locals)
        # SecAgg_end = time.time()
        # print('SecAgg', SecAgg_end-SecAgg_start)

        """
        Byzantine robust
        """
        w_glob = byzantine_robust_agg(args, w_locals, w_glob, all_local_updates, gamma=0.0001, method=args.byzantine)
        # CRT
        # w_glob = CRT_FedAvg(w_locals)
        # copy weight to net_glob
        net_glob.load_state_dict(w_glob)

        # print loss
        loss_avg = sum(loss_locals) / len(loss_locals)
        print('Round {:3d}, Average loss {:.3f}'.format(iter, loss_avg))
        loss_train.append(loss_avg)

        # 测试每一epoch准确率并记录作图
        acc_test_epoch, loss_test_epoch = test_img(net_glob, dataset_test, args)
        val_acc_list.append(acc_test_epoch)
    # # 保存本地训练时间
    # np.savetxt(
    #     './save/verifyDFL/all_local_train_time_epoch{}_batch{}_lr{}_dataset{}.txt'.format(args.local_ep, args.local_bs,
    #                                                                                       args.lr,args.dataset), all_local_train_time)

    np.savetxt(
        './save/priDFL/Major/val_acc_PriDFL_epoch{}_batch{}_lr{}_split{}_{}_poisoning{}_{}_{}_{}_{}.txt'.format(args.local_ep, args.local_bs,
                                                                                          args.lr,
                                                                                          args.local_dataset_splits,
                                                                                          args.dataset, args.poisoning,
                                                                                          args.byzantine,args.poison_type,
                                                                                          args.topology,args.seed),
        val_acc_list)
    np.savetxt('./save/priDFL/Major/train_loss_PriDFL_epoch{}_batch{}_lr{}_split{}_{}_poisoning{}_{}_{}_{}_{}.txt'.format(args.local_ep,
                                                                                                    args.local_bs,
                                                                                                    args.lr,
                                                                                                    args.local_dataset_splits,
                                                                                                    args.dataset, args.poisoning,
                                                                                                    args.byzantine,args.poison_type,
                                                                                                    args.topology,args.seed
                                                                                                    ),
               loss_train)
