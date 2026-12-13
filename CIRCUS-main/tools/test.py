import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch.nn import functional


def compute_recon_loss(x, recon_data, transformer, sigmas):
    size = x.size()[0]
    """reconstruction loss"""
    #计算重建损失。
    st = 0
    loss = []
    for item in transformer.output_info:
        if item[1] != 'softmax':
            ed = st + item[0]
            std = sigmas[st]
            eq = x[:,st:ed] - torch.tanh(recon_data[:, st:ed])
            loss.append((eq**2 / 2 / (std**2)).sum())
            loss.append(torch.log(std) * size)
            st = ed
        else:
            ed = st + item[0]
            tmp = functional.cross_entropy(recon_data[:, st:ed], torch.argmax(x[:, st:ed],dim=-1),reduction='sum')
            loss.append(tmp)
            st = ed
    #验证处理完所有特征
    assert st == recon_data.size()[1]
    return sum(loss) / size


def test_model(testmodel, test_data, test_label, test_loader, path_testmodel, args):
    testmodel.load_state_dict(torch.load(path_testmodel, map_location=args.device))
    return test_causal_testmodel(testmodel, test_loader, args)


def test_causal_testmodel(testmodel, test_loader, args):
    if args.model_name == 'DNN':
        return Test_DNN(testmodel, test_loader, args)
    if args.model_name == 'ResNet':
        return Test_ResNet(testmodel, test_loader, args)
    raise ValueError(f"Unsupported classifier: {args.model_name}")


def Test_DNN(testmodel, test_loader, args):
    return _evaluate_classifier(testmodel, test_loader, args)


def Test_ResNet(testmodel, test_loader, args):
    return _evaluate_classifier(testmodel, test_loader, args)


@torch.no_grad()
def _evaluate_classifier(testmodel, test_loader, args):
    testmodel.eval()
    all_labels = []
    all_preds = []
    for test_x, test_y in test_loader:
        output = testmodel(test_x.to(args.device))
        all_labels.extend(test_y.detach().cpu().reshape(-1).numpy())
        all_preds.extend(output.cpu().reshape(-1).numpy())

    labels = np.asarray(all_labels)
    predicted = (np.asarray(all_preds) >= 0.5).astype(int)
    accuracy = float(np.mean(predicted == labels))
    auc = roc_auc_score(labels, all_preds)
    f1 = f1_score(labels, predicted)
    return [accuracy, auc, f1]
