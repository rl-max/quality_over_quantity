import argparse
import json
import numpy as np
import time
import os
import pickle

from collections import OrderedDict

import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
import traceback

import robomimic
import robomimic.utils.train_utils as TrainUtils
import robomimic.utils.torch_utils as TorchUtils
import robomimic.utils.obs_utils as ObsUtils
import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.file_utils as FileUtils
from robomimic.config import config_factory
from robomimic.algo import algo_factory, RolloutPolicy
from robomimic.utils.log_utils import PrintLogger, DataLogger, flush_warnings
from copy import copy
import utils
import cache_gradient_compress as cache_gradient

    
def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="",
        help="(optional) path to a config json that will be used to override the default settings. \
            If omitted, default settings are used. This is the preferred way to run experiments.",
    )    

    parser.add_argument(
        "--algo",
        type=str
    )

    parser.add_argument('--train_data', default='')
    parser.add_argument('--val_data', default='')
    
    parser.add_argument('--calculate_train_grad', action='store_true')
    parser.add_argument('--calculate_val_grad', action='store_true')

    parser.add_argument('--val_save_name', default='', type=str)
    parser.add_argument('--train_save_name', default='', type=str)
    parser.add_argument('--score_save_name', default='', type=str)

    parser.add_argument('--num_val_demos', default=None, type=int)
    parser.add_argument('--indexes', default=None, type=utils.parse_tuple)

    parser.add_argument('--model_path', default='')
    parser.add_argument('--K', default=2**12, type=int)  # Sets Gym, PyTorch and Numpy seeds



    parser.add_argument('--seed', default=43, type=int)  # Sets Gym, PyTorch and Numpy seeds
    parser.add_argument('--device', default='cuda', type=str)
    parser.add_argument('--save_path', default='', type=str)
    
    parser.add_argument("--not_normalize", action="store_true")
    parser.add_argument("--use_layers", default=None, nargs="+", type=str)
    
    args = parser.parse_args()
    return args


def calculate_influence(args, config, shape_meta, device):
    ckpt_path = args.model_path
    policy, ckpt_dict = FileUtils.policy_from_checkpoint(ckpt_path=ckpt_path, device=device, verbose=True)

    train_data, _ = TrainUtils.load_data_for_training(config, obs_keys=shape_meta["all_obs_keys"])
    expert_data = TrainUtils.dataset_factory(config, 
                                             config.all_obs_keys, 
                                             num_demos=args.num_val_demos,
                                             dataset_path=args.val_data,
                                             indexes=args.indexes)

                
    obs_normalization_stats = None
    if config.train.hdf5_normalize_obs:
        obs_normalization_stats = train_data.get_obs_normalization_stats()
    

    train_save_name = '' if args.train_save_name is None else f"_{args.train_save_name}"
    val_save_name = '' if args.val_save_name is None else f"_{args.val_save_name}"

    
    if args.calculate_train_grad:
        cache_gradient.cache_and_save_gradient(policy, 
                                                os.path.dirname(args.model_path),
                                                obs_normalization_stats,
                                                train_data,
                                                save_name=f'{args.save_path}/rapid_grad_train{train_save_name}.pt',
                                                K=args.K,
                                                use_layers=args.use_layers,
                                                device=args.device,
                                                normalize=not args.not_normalize,
                                                )
        
    if args.calculate_val_grad:
        cache_gradient.cache_and_save_gradient(policy, 
                                                os.path.dirname(args.model_path),
                                                obs_normalization_stats,
                                                expert_data,
                                                save_name=f'{args.save_path}/rapid_grad_val{val_save_name}.pt',
                                                K=args.K,
                                                use_layers=args.use_layers,
                                                device=args.device,
                                                normalize=not args.not_normalize,
                                                )

    rapid_grad_train = torch.load(f"{args.save_path}/rapid_grad_train{train_save_name}.pt")
    rapid_grad_val = torch.load(f"{args.save_path}/rapid_grad_val{val_save_name}.pt")
    
    rapid_datainf = utils.rapid_tracin(rapid_grad_train, rapid_grad_val, np.arange(len(expert_data)))
    np.save(f"{args.save_path}/rapid_tracin_{args.score_save_name}.npy", rapid_datainf)
    
    
def main(args):
    os.makedirs(args.save_path, exist_ok=True)

    if args.config is not None:
        ext_cfg = json.load(open(args.config, 'r'))
        config = config_factory(ext_cfg["algo_name"])
        
        with config.values_unlocked():
            config.update(ext_cfg)
    else:
        config = config_factory(args.algo)

    if args.train_data is not None:
        config.train.data = args.train_data

    # how to normalize the observation
    ObsUtils.initialize_obs_utils_with_config(config)
    # get torch device
    device = TorchUtils.get_torch_device(device=args.device)
    
    # env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path=config.train.data)
    shape_meta = FileUtils.get_shape_metadata_from_dataset(
        dataset_path=config.train.data,
        all_obs_keys=config.all_obs_keys,
        verbose=True
    )

    config.lock()
    res_str = "finished run successfully!"
    try:
        calculate_influence(args, config, shape_meta, device=device)
    except Exception as e:
        res_str = "run failed with error:\n{}\n\n{}".format(e, traceback.format_exc())
    print(res_str)
    

if __name__ == '__main__':
    args = parse_arguments()
    main(args)