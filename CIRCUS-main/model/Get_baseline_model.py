"""Evaluate a saved DNN or ResNet, or train it on the fixed experiment split."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.Set_model import DNN_class, ResNet_Class
from tools.test import test_causal_testmodel
from tools.train import train_model
from tools.utils import load_dataprep_datatransformer


def parse_bool(value):
    if value.lower() in ('true', '1'):
        return True
    if value.lower() in ('false', '0'):
        return False
    raise argparse.ArgumentTypeError('Expected True or False')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='credit',
                        choices=['adult', 'bail', 'bank', 'credit', 'nutrition'])
    parser.add_argument('--model_name', default='DNN', choices=['DNN', 'ResNet'])
    parser.add_argument('--batch_sizes', type=int, default=128)
    parser.add_argument('--train_epochs', type=int, default=600)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--verbose', type=parse_bool, default=True)
    parser.add_argument('--train_model', nargs='?', const=True, type=parse_bool, default=False,
                        help='Train a new classifier. By default, evaluate the existing weights.')
    parser.add_argument('--save_flag', nargs='?', const=True, type=parse_bool, default=False,
                        help='With --train_model, overwrite the main experiment weights.')
    args = parser.parse_args()
    if args.save_flag and not args.train_model:
        parser.error('--save_flag requires --train_model')
    if args.train_model and (args.batch_sizes < 2 or args.train_epochs < 1):
        parser.error('Training requires a batch size of at least 2 and at least 1 epoch.')

    args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(args.seed)
    path_model = ROOT / 'model_save' / 'fairness_model' / args.model_name / f'{args.dataset}.pt'
    split_dir = ROOT / 'CIRCUS_data' / args.dataset
    prep_path = ROOT / 'model_save' / 'dataprep' / f'{args.dataset}.pkl'
    data_prep, _ = load_dataprep_datatransformer(prep_path, None)
    data = torch.from_numpy(data_prep.df.to_numpy(dtype=np.float32))

    def load_split(name):
        indices = np.load(split_dir / f'{name}.npy')
        rows = data[indices]
        features, labels = rows[:, :-1], rows[:, -1]
        training = name == 'train'
        # Batch normalization cannot use a single training example.
        loader = DataLoader(TensorDataset(features, labels), batch_size=args.batch_sizes,
                            shuffle=training, drop_last=training and len(rows) % args.batch_sizes == 1)
        return features, labels, loader

    classifier = DNN_class if args.model_name == 'DNN' else ResNet_Class
    model = classifier((None, data.shape[1] - 1)).to(args.device)
    if args.train_model:
        if args.save_flag:
            path_model.parent.mkdir(parents=True, exist_ok=True)
        train_x, train_y, train_loader = load_split('train')
        valid_x, valid_y, valid_loader = load_split('valid')
        train_model(model, train_loader, valid_loader, train_x, train_y,
                    valid_x, valid_y, path_model, args)
    else:
        model.load_state_dict(torch.load(path_model, map_location=args.device))

    _, _, test_loader = load_split('test')
    with torch.no_grad():
        results = test_causal_testmodel(model, test_loader, args)
    print(f'{args.dataset} {args.model_name} accuracy={results[0]:.4f} '
          f'AUC={results[1]:.4f} F1={results[2]:.4f}')


if __name__ == '__main__':
    main()
