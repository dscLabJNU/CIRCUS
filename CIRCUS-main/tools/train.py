import random

import numpy as np
import torch
from torch import optim
from torch.nn import functional, init
from tqdm import tqdm

from tools.data_transformer import transform

device = "cuda" if torch.cuda.is_available() else "cpu"


def weights_init(m):
    classname = m.__class__.__name__

    if classname.find('Conv') != -1:
        init.normal_(m.weight.data, 0.0, 0.02)

    elif classname.find('BatchNorm') != -1:
        init.normal_(m.weight.data, 1.0, 0.02)
        init.constant_(m.bias.data, 0)


def compute_recon_loss(x, recon_data, transformer, s_transformer_index):
    size = x.size()[0]
    """reconstruction loss"""
    #计算重建损失。
    st = 0
    loss = []
    index = 0
    for item in transformer.output_info:
        if item[1] != 'softmax':
            ed = st + item[0]
            loss.append(functional.mse_loss(torch.tanh(recon_data[:, st:ed]), x[:,st:ed]))
            st = ed
        else:
            ed = st + item[0]
            if index == s_transformer_index:
                st = ed
            else:
                tmp = functional.cross_entropy(recon_data[:, st:ed], torch.argmax(x[:, st:ed],dim=-1),reduction='sum')
                loss.append(tmp)
                st = ed
        index += 1
    #验证处理完所有特征
    assert st == recon_data.size()[1]
    return sum(loss) / size


def train_CITGAN(citgan, Mf, Mg,
                 transformer, data_sampler, index,
                 path_Late_final_model, path_Disc_final_model, path_Cgen_final_model, path_Mf_model, path_Mg_model,
                 args, logger_train, logger_valid,
                 train_loader, valid_loader,s_probabilities):
    if args.train_CITGAN:
        params_without_delta_Mf = [param for name, param in Mf.named_parameters()]
        params_without_delta_Mg = [param for name, param in Mg.named_parameters()]

        optimizer_f = optim.Adam(params_without_delta_Mf, lr=1e-3)
        optimizer_g = optim.Adam(params_without_delta_Mg, lr=1e-3)

        params_late = [param for name, param in citgan.late.named_parameters()]
        params_cgen = [param for name, param in citgan.cgen.named_parameters()]
        params_disc = [param for name, param in citgan.disc.named_parameters()]

        disc_optimizer_params = dict(lr=args.disc_lr, betas=(0.5, 0.9), eps=1e-3, weight_decay=args.l2scale)#若是credit，则是2e-4
        late_optimizer_params = dict(lr=args.late_lr, betas=(0.5, 0.9), eps=1e-3, weight_decay=args.l2scale)
        cgen_optimizer_params = dict(lr=args.late_lr, betas=(0.5, 0.9), eps=1e-3, weight_decay=args.l2scale)

        optimizer_disc = optim.Adam(params_disc, **disc_optimizer_params)#针对鉴别器的优化器
        optimizer_late_cgen = optim.Adam([{'params':params_late, **late_optimizer_params},{'params':params_cgen, ** cgen_optimizer_params}])

        #初始化参数
        citgan.late.apply(weights_init)
        train_CITGAN_epochs(citgan, Mf, Mg,
                optimizer_late_cgen, optimizer_disc,  optimizer_f, optimizer_g,
                transformer, data_sampler, args, index, logger_train, logger_valid,
                train_loader, valid_loader,s_probabilities)
        if args.save_flag == True:
            torch.save(citgan.late.state_dict(), path_Late_final_model)
            print('saved final Late model in: ', path_Late_final_model)
            torch.save(citgan.disc.state_dict(), path_Disc_final_model)
            print('saved final Disc model in: ', path_Disc_final_model)
            torch.save(citgan.cgen.state_dict(), path_Cgen_final_model)
            print('saved final Cgen model in: ', path_Cgen_final_model)
            torch.save(Mf.state_dict(), path_Mf_model)
            print('saved final Mf model in: ', path_Mf_model)
            torch.save(Mg.state_dict(), path_Mg_model)
            print('saved final mG model in: ', path_Mg_model)
    else:
        print('loaded late model from: ', path_Late_final_model)
        citgan.late.load_state_dict(torch.load(path_Late_final_model, map_location=args.device))
        print('loaded disc model from: ', path_Disc_final_model)
        citgan.disc.load_state_dict(torch.load(path_Disc_final_model, map_location=args.device))
        print('loaded cgen model from: ', path_Cgen_final_model)
        citgan.cgen.load_state_dict(torch.load(path_Cgen_final_model, map_location=args.device))
        print('loaded Mf model from: ', path_Mf_model)
        Mf.load_state_dict(torch.load(path_Mf_model, map_location=args.device))
        print('loaded mG model from: ', path_Mg_model)
        Mg.load_state_dict(torch.load(path_Mg_model, map_location=args.device))


#生成和编码一起训练
#生成器+编码器有四项损失，分别是重构、先验、HGR和重构鉴别
#生成器有噪声鉴别
#鉴别器有真实鉴别+重构鉴别+噪声鉴别

def train_CITGAN_epochs(citgan, Mf, Mg,
                optimizer_late_cgen, optimizer_disc,  optimizer_f, optimizer_g,
                transformer, data_sampler, args, index, logger_train, logger_valid,
                train_loader, valid_loader,s_probabilities):
    epoch_iterator = tqdm(range(args.train_epochs), disable=(not args.verbose))
    if args.verbose:
        description = 'Late. ({late:.2f}) | Cgen. ({cgen:.2f})  | Discrim. ({disc:.2f})| All. ({all:.2f})'
        epoch_iterator.set_description(description.format(late=0, cgen=0, disc=0, all=0))
    device = args.device
    weight_recon = 6.0
    weight_prior = 10.0
    weight_adv = 2.0
    train_epochs_num = args.train_epochs_num
    valid_epochs_num = args.valid_epochs_num
    citgan.train()
    citgan.late.train()
    citgan.cgen.train()
    disc_epoch = 3
    for epoch in epoch_iterator:
        late_loss = 0
        cgen_loss = 0
        disc_loss = 0
        hgr_loss = 0
        recon_loss = 0
        kl_loss = 0
        loss_cgen_recon = 0
        loss_cgen_random = 0
        late_cgen_loss = 0
        if args.verbose:
            print(weight_recon, weight_prior, weight_adv)
        if epoch > args.train_epochs // 2:  # 中期后减小重构损失权重
            weight_recon = max(4, weight_recon * 0.99)
        if epoch > args.train_epochs // 4:  # 初期后减少对KL损失的依赖
            weight_prior = max(2, weight_prior * 0.99)
        if epoch > args.train_epochs // 3:  # 逐步加强对抗损失
            disc_epoch = 1
            weight_adv = min(4, weight_adv * 1.01)

        for idx, train_data in enumerate(train_loader):
            train_size = train_data[0].size()[0]
            x = train_data[0]
            #补齐
            if train_size < args.batch_sizes:
                num = args.batch_sizes - train_size
                sample_data = torch.Tensor(data_sampler.sample(num, None, None))
                x = torch.cat((x, sample_data), dim = 0)
            x = x.to(args.device)
            s = x[:,index[args.s_index]].to(args.device)
            for i in range(disc_epoch):
                optimizer_disc.zero_grad()
                #噪声数据
                u_mu, u_logvar, u_sample, x_recon, x_recon_act = citgan(x)#x_recon_act是重构的激活后的
                u_random = torch.randn(args.batch_sizes, args.u_dim).to(device)
                s_random = torch.tensor(random.choices(args.s_values, k=args.batch_sizes)).to(device)
                x_random, x_random_act = citgan.forward_u_s(u_random.detach(), s_random.detach())#用噪声生成的
                x_trans = transform(x, citgan.dside, citgan.disc_fno)
                x_random_trans = transform(x_random_act, citgan.dside, citgan.disc_fno)
                x_recon_trans = transform(x_recon_act, citgan.dside, citgan.disc_fno)
                y = citgan.disc(x_trans.detach())
                y_recon = citgan.disc(x_recon_trans.detach())
                y_random = citgan.disc(x_random_trans.detach())
                #计算梯度惩罚
                pen1 = citgan.calc_gradient_penalty(
                    x, x_random_act, device
                    )
                pen2 = citgan.calc_gradient_penalty(
                    x, x_recon_act, device
                    )
                #数据越真实，disc鉴别的值越大
                loss_disc = torch.mean(y_random) + torch.mean(y_recon) - 2 * torch.mean(y)
                #鉴别器损失+优化
                loss_disc.backward(retain_graph=True)
                pen1.backward(retain_graph=True)
                pen2.backward()
                optimizer_disc.step()
            #重构数据
            u_mu, u_logvar, u_sample, x_recon, x_recon_act = citgan(x)#x_recon_act是重构的激活后的
            if epoch > args.epoch_startHGR:
                Mf.train()
                Mg.train()
                for k in range(args.epochs_hgr):
                    optimizer_f.zero_grad()
                    optimizer_g.zero_grad()

                    pred_F  = Mf(u_sample.detach().to(device))
                    pred_G  = Mg(s.detach().to(device))

                    pred_F_norm = (pred_F-torch.mean(pred_F))/torch.sqrt((torch.std(pred_F).pow(2)+args.epsilon))
                    pred_G_norm = (pred_G-torch.mean(pred_G))/torch.sqrt((torch.std(pred_G).pow(2)+args.epsilon))

                    ret = torch.mean(pred_F_norm*pred_G_norm)
                    loss_HGR = - ret  # maximize
                    loss_HGR.backward()

                    optimizer_f.step()
                    optimizer_g.step()
                # #HGR loss
                pred_F  = Mf(u_sample.to(device))
                pred_G  = Mg(s.to(device))
                pred_F_norm = (pred_F-torch.mean(pred_F))/torch.sqrt((torch.std(pred_F).pow(2)+args.epsilon))
                pred_G_norm = (pred_G-torch.mean(pred_G))/torch.sqrt((torch.std(pred_G).pow(2)+args.epsilon))
                loss_HGR = torch.mean(pred_F_norm * pred_G_norm)
            optimizer_late_cgen.zero_grad()
            # # #KL散度 loss
            prior_loss = torch.mean(-0.5 * torch.sum(1 + u_logvar - u_mu.pow(2) - u_logvar.exp(), dim=1), dim=0)
            #重构损失
            rec_loss = compute_recon_loss(x, x_recon, transformer,args.s_transformer_index)
            #噪声数据
            u_random = (torch.randn(args.batch_sizes, args.u_dim)).to(device)
            s_random = torch.tensor(random.choices(args.s_values, k=args.batch_sizes)).to(device)
            x_random, x_random_act = citgan.forward_u_s(u_random.detach(), s_random.detach())
            # #disc评分
            x_random_trans = transform(x_random_act, citgan.dside, citgan.disc_fno)
            y_random = citgan.disc(x_random_trans)
            cgen_random_loss = -(torch.mean(y_random))
            x_recon_trans = transform(x_recon_act, citgan.dside, citgan.disc_fno)
            y_recon = citgan.disc(x_recon_trans)
            cgen_recon_loss = -(torch.mean(y_recon))#希望torch.mean(y_recon)大，所以是cgen_recon_loss小
            if epoch <= args.epoch_startHGR:
                loss_late_cgen = weight_recon * rec_loss + weight_prior * prior_loss + weight_adv * (cgen_recon_loss + cgen_random_loss)

            else:
                loss_late_cgen = args.betahgr * loss_HGR + weight_recon * rec_loss + weight_prior * prior_loss + weight_adv * (cgen_recon_loss + cgen_random_loss)

            loss_late_cgen.backward()
            optimizer_late_cgen.step()
            if np.isnan(loss_late_cgen.detach().cpu().item()):
                for name, param in citgan.named_parameters():
                    if param.requires_grad:
                        print(name, param.data.norm(), param.grad.norm())


            if epoch > args.epoch_startHGR:
                hgr_loss += loss_HGR.detach().cpu().item()
                late_loss += loss_HGR.detach().cpu().item() + prior_loss.detach().cpu().item()
            else:
                hgr_loss = 0
                late_loss += prior_loss.detach().cpu().item()
            recon_loss += rec_loss.detach().cpu().item()
            kl_loss += prior_loss.detach().cpu().item()
            loss_cgen_recon += cgen_recon_loss.detach().cpu().item()
            late_cgen_loss += loss_late_cgen.detach().cpu().item()
            loss_cgen_random += cgen_random_loss.detach().cpu().item()
            disc_loss += loss_disc.detach().cpu().item()
            cgen_loss += rec_loss.detach().cpu().item() + cgen_recon_loss.detach().cpu().item() + cgen_random_loss.detach().cpu().item()


        if args.verbose:
            epoch_iterator.set_description(
                description.format(late = late_loss/train_epochs_num, cgen = cgen_loss/train_epochs_num, disc=disc_loss/train_epochs_num, all=late_cgen_loss/train_epochs_num)
            )
        logger_train.info('Epoch {:d}'.format(epoch))
        logger_train.info('###Train###')
        logger_train.info('loss_disc:{:.4f}'.format(disc_loss/train_epochs_num))#如果这个越来越小，说明鉴别器越来越好
        logger_train.info('loss_cgen_recon:{:.4f}'.format(loss_cgen_recon/train_epochs_num))# 如果这个越来越小，说明生成器越来越好
        logger_train.info('loss_HGR:{:.4f}'.format(hgr_loss /train_epochs_num))#如果这个越来越小，说明编码器的U和S独立
        logger_train.info('loss_KL:{:.4f}'.format(kl_loss/train_epochs_num))#如果这个越来越小，说明编码器的U接近正态分布
        logger_train.info('loss_recon:{:.4f}'.format(recon_loss/train_epochs_num))#如果这个越来越小，说明重构数据接近于原始数据
        logger_train.info('loss_cgen_random:{:.4f}'.format(loss_cgen_random/train_epochs_num))##如果这个越来越小，说明生成器越来越好
        if epoch % 10 == 0:
            logger_valid.info('\n###########################\n')
            Mf.eval()
            Mg.eval()
            citgan.late.eval()
            citgan.cgen.eval()
            citgan.disc.eval()
            loss_Disc_valid = 0
            loss_KL_valid = 0
            loss_HGR_valid = 0
            loss_Construct_valid = 0
            loss_Cgen_rec_valid = 0
            loss_Cgen_random_valid = 0
            for idx, valid_data in enumerate(valid_loader):
                valid_size = valid_data[0].size()[0]
                x_ = valid_data[0]
                if valid_size < args.batch_sizes:
                    num =  args.batch_sizes - valid_size
                    # 验证集的最后一批只用验证样本补齐。
                    sample_data = x_[torch.randint(valid_size, (num,))]
                    x_ = torch.cat((x_, sample_data), dim = 0)
                x_ = x_.to(args.device)
                s_ = x_[:,index[args.s_index]].to(args.device)
                #重构数据
                u_mu_, u_logvar_, u_sample_, x_recon_, x_recon_act_ = citgan(x_)

                #噪声数据
                u_random_ = (torch.randn(args.batch_sizes, args.u_dim)).to(device)
                s_random_ = torch.tensor(random.choices(args.s_values, k=args.batch_sizes)).to(device)
                x_random_, x_random_act_ = citgan.forward_u_s(u_random_, s_random_)
                x_trans_ = transform(x_, citgan.dside, citgan.disc_fno)
                x_random_trans_ = transform(x_random_act_, citgan.dside, citgan.disc_fno)
                x_recon_trans_ = transform(x_recon_act_, citgan.dside, citgan.disc_fno)
                #disc
                y_ = citgan.disc(x_trans_)
                y_recon_ = citgan.disc(x_recon_trans_)
                y_random_ = citgan.disc(x_random_trans_)
                #计算梯度惩罚
                loss_disc_ = torch.mean(y_random_)  + torch.mean(y_recon_) - 2 * torch.mean(y_)
                #HGR loss
                if epoch > args.epoch_startHGR:
                    pred_F_  = Mf(u_sample_)
                    pred_G_  = Mg(s_)
                    pred_F_norm_ = (pred_F_-torch.mean(pred_F_))/torch.sqrt((torch.std(pred_F_).pow(2)+args.epsilon))
                    pred_G_norm_ = (pred_G_-torch.mean(pred_G_))/torch.sqrt((torch.std(pred_G_).pow(2)+args.epsilon))
                    loss_HGR_ = torch.mean(pred_F_norm_ * pred_G_norm_)

                #KL散度 loss
                prior_loss_ = torch.mean(-0.5 * torch.sum(1 + u_logvar_ - u_mu_.pow(2) - u_logvar_.exp(), dim=1), dim=0)
                #重构损失
                rec_loss_ = compute_recon_loss(x_, x_recon_, transformer,args.s_transformer_index)
                #disc评分
                cgen_recon_loss_ = -torch.mean(y_recon_)
                cgen_random_loss_ = -torch.mean(y_random_)
                if epoch > args.epoch_startHGR:
                    loss_HGR_valid += loss_HGR_.detach().cpu().item()
                else:
                    loss_HGR_valid = 0
                loss_Disc_valid += loss_disc_.detach().cpu().item()
                loss_Construct_valid += rec_loss_.detach().cpu().item()
                loss_KL_valid += prior_loss_.detach().cpu().item()
                loss_Cgen_rec_valid += cgen_recon_loss_.detach().cpu().item()
                loss_Cgen_random_valid += cgen_random_loss_.detach().cpu().item()

            logger_valid.info('\n###Valid###')
            logger_valid.info('epoch: {:d}'.format(epoch))
            logger_valid.info('loss_disc_eva: {:.4f}'.format(loss_Disc_valid / valid_epochs_num))
            logger_valid.info('loss_cgen_recon_eva: {:.4f}'.format(loss_Cgen_rec_valid / valid_epochs_num))
            logger_valid.info('loss_cgen_random_eva:{:.4f}'.format(loss_Cgen_random_valid / valid_epochs_num))
            logger_valid.info('loss_HGR_eva:{:.4f}'.format(loss_HGR_valid / valid_epochs_num))
            logger_valid.info('loss_kl_eva:{:.4f}'.format(loss_KL_valid / valid_epochs_num))
            logger_valid.info('loss_recon_eva:{:.4f}'.format(loss_Construct_valid / valid_epochs_num))
            logger_valid.info('\n###########################\n')


        citgan.train()
        citgan.late.train()
        citgan.cgen.train()
        Mf.train()
        Mg.train()


def train_model(network, train_loader, valid_loader, train_data, train_label, valid_data, valid_label, path_model, args):
    if not args.train_model:
        network.load_state_dict(torch.load(path_model, map_location=args.device))
        print('loaded fairness-test model from: ', path_model)
        return

    optimizer = optim.Adam(network.parameters(), lr=args.learning_rate, betas=(0.5, 0.9),
                           eps=1e-3, weight_decay=args.weight_decay)
    if args.model_name == 'DNN':
        Train_DNN_class(network, optimizer, train_loader, valid_loader, args)
    elif args.model_name == 'ResNet':
        Train_ResNet_class(network, optimizer, train_loader, valid_loader, args)
    else:
        raise ValueError(f"Unsupported classifier: {args.model_name}")

    if args.save_flag and path_model is not None:
        torch.save(network.state_dict(), path_model)
        print('saved fairness-test model in: ', path_model)


def Train_DNN_class(network, optimizer, train_loader, valid_loader, args):
    return _train_binary_classifier(network, optimizer, train_loader, valid_loader, args)


def Train_ResNet_class(network, optimizer, train_loader, valid_loader, args):
    return _train_binary_classifier(network, optimizer, train_loader, valid_loader, args)


def _train_binary_classifier(network, optimizer, train_loader, valid_loader, args):
    epoch_iterator = tqdm(range(args.train_epochs), disable=(not args.verbose))
    if args.verbose:
        description = 'train_bceloss. ({train_bceloss:.2f}) | train_accuracy. ({train_accuracy:.2f}) | val_bceloss. ({val_bceloss:.2f}) | val_accuracy. ({val_accuracy:.2f})'
        epoch_iterator.set_description(description.format(train_bceloss=0, train_accuracy=0, val_bceloss=0, val_accuracy=0))

    criterion = torch.nn.BCELoss()

    for epoch in epoch_iterator:
        # 初始化训练指标
        bceloss_train = 0.0
        correct_predictions_train = 0
        total_samples_train = 0

        # 训练模式
        network.train()
        for train_x, train_y in train_loader:
            x = train_x.to(args.device)
            y = train_y.to(args.device).type(torch.float)
            # 前向传播
            output = network(x)
            if output.shape != y.shape:
                output = output.reshape_as(y)
            # 损失计算
            loss = criterion(output, y)

            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 累加损失
            bceloss_train += loss.detach().cpu().item() * y.size(0)  # 按批次大小加权

            # 统计正确预测数量
            pred_label = (output >= 0.5).type(torch.int)
            correct_predictions_train += (pred_label == y.type(torch.int)).sum().item()

            # 累加样本总数
            total_samples_train += y.size(0)

        # 计算平均训练损失和准确率
        avg_bceloss_train = bceloss_train / total_samples_train
        accuracy_train = correct_predictions_train / total_samples_train


        # 初始化验证指标
        bceloss_val = 0.0
        correct_predictions_val = 0
        total_samples_val = 0
        if epoch % 10 == 0:
            # 验证模式
            network.eval()
            with torch.no_grad():
                for valid_x, valid_y in valid_loader:
                    x = valid_x.to(args.device)
                    y = valid_y.to(args.device).type(torch.float)

                    # 前向传播
                    output = network(x)
                    if output.shape != y.shape:
                        output = output.reshape_as(y)

                    # 损失计算
                    loss = criterion(output, y)

                    # 累加损失
                    bceloss_val += loss.detach().cpu().item() * y.size(0)

                    # 统计正确预测数量
                    pred_label = (output >= 0.5).type(torch.int)
                    correct_predictions_val += (pred_label == y.type(torch.int)).sum().item()

                    # 累加样本总数
                    total_samples_val += y.size(0)

            # 计算平均验证损失和准确率
            avg_bceloss_val = bceloss_val / total_samples_val
            accuracy_val = correct_predictions_val / total_samples_val

            # 更新进度条描述
            if args.verbose:
                epoch_iterator.set_description(
                    description.format(
                        train_bceloss=avg_bceloss_train,
                        train_accuracy=accuracy_train,
                        val_bceloss=avg_bceloss_val,
                        val_accuracy=accuracy_val,
                    )
                )
        else:
            if args.verbose:
                epoch_iterator.set_description(
                    description.format(
                        train_bceloss=avg_bceloss_train,
                        train_accuracy=accuracy_train,
                        val_bceloss=0,
                        val_accuracy=0,
                    )
                )
