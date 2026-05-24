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
from robomimic.config.classifier_config import VAEEmbeddingConfig
from copy import copy
from tqdm import tqdm
import utils


HOME_DIR = os.environ["IF_BC_PLUS"]
SCORE_DIR = f"{HOME_DIR}/logs/scores"
DATASET_DIR = f"{HOME_DIR}/logs/dataset"


def parse_arguments():
    parser = argparse.ArgumentParser()
    # Experiment

    parser.add_argument(
        "--config",
        type=str,
        default="robomimic/exps/templates/embedder_vae_image.json",
        help="(optional) path to a config json that will be used to override the default settings. \
            If omitted, default settings are used. This is the preferred way to run experiments.",
    )

    parser.add_argument(
        "--algo",
        type=str,
        help="(optional) name of algorithm to run. Only needs to be provided if --config is not provided",
    )

    parser.add_argument("--embedding", default="vae", type=str)

    parser.add_argument(
        "--train_data", default=""
    )
    parser.add_argument(
        "--val_data", default=""
    )
    parser.add_argument("--save_name", default="", type=str)

    parser.add_argument("--num_val_demos", default=None, type=int)

    parser.add_argument(
        "--vae_path",
        default="",
    )
    parser.add_argument(
        "--seed", default=43, type=int
    )  # Sets Gym, PyTorch and Numpy seeds
    parser.add_argument("--device", default="cuda:0", type=str)
    parser.add_argument("--save_path", default="", type=str)

    args = parser.parse_args()
    return args


def set_path(args):
    if args.save_path is None:
        save_path = SCORE_DIR
    else:
        save_path = args.save_path

    train_data_path = os.path.join(DATASET_DIR, f"train_dataset/{args.train_data}.pkl")
    val_data_path = os.path.join(DATASET_DIR, f"val_dataset/{args.val_data}.pkl")

    return train_data_path, val_data_path, save_path


def embed_state_action(
    train_actions: np.ndarray,
    train_states: np.ndarray,
    val_actions: np.ndarray,
    val_states: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    train_embedding = np.concatenate((train_actions, train_states), axis=1)
    val_embedding = np.concatenate((val_actions, val_states), axis=1)
    return train_embedding, val_embedding


def calculate_bounds_optimized(train_embedding, val_embedding, batch_size=1000):
    """
    Optimized version of calculate_bounds using batch processing.
    """
    similarity_matrix = -pairwise_l2_distance_batch(
        train_embedding, val_embedding, batch_size
    )
    F_plus = np.max(similarity_matrix)
    F_minus = np.min(np.max(similarity_matrix, axis=1))
    print(f"F_plus: {F_plus}. F_minus: {F_minus}")
    return F_plus, F_minus, similarity_matrix


def retrieve_transitions(train_embedding, val_embedding):
    """
    Retrieve transitions based on the retrieval condition.
    """
    # Step 1: Calculate F+ and F-
    F_plus, F_minus, similarity_matrix = calculate_bounds_optimized(
        train_embedding, val_embedding
    )

    # Step 2: Check the retrieval condition for each element in train_embedding
    max_similarity_per_train = np.max(similarity_matrix, axis=1)

    # Compute normalized similarity improvement
    normalized_similarity = (max_similarity_per_train - F_minus) / (F_plus - F_minus)

    return normalized_similarity


def pairwise_l2_distance_batch(embedding_a, embedding_b, batch_size=1000):
    """
    Compute pairwise L2 distances in batches to reduce memory usage.
    Args:
        embedding_a: ndarray of shape (N, D)
        embedding_b: ndarray of shape (M, D)
        batch_size: Size of batches for embedding_a
    Returns:
        distances: ndarray of shape (N, M) containing pairwise L2 distances
    """
    N, D = embedding_a.shape
    M = embedding_b.shape[0]
    distances = np.zeros((N, M), dtype=np.float32)  # Result storage
    print("Batch computing the distance between embeddings")
    for i in tqdm(range(0, N, batch_size)):
        # Process a batch of size `batch_size` from embedding_a
        batch_a = embedding_a[i : i + batch_size]  # Shape: (batch_size, D)

        # Compute pairwise L2 distances for this batch
        batch_distances = np.linalg.norm(
            batch_a[:, None, :] - embedding_b[None, :, :], axis=-1
        )

        # Store the result in the appropriate slice
        distances[i : i + batch_size] = batch_distances
    print("Batch computing the distance complete")
    return distances


def calculate_retrieval(args, config, shape_meta, device):
    train_data, _ = TrainUtils.load_data_for_training(
        config, obs_keys=shape_meta["all_obs_keys"]
    )
    expert_data = TrainUtils.dataset_factory(
        config,
        config.all_obs_keys,
        num_demos=args.num_val_demos,
        dataset_path=args.val_data,
    )
    print(f"Length of train_data: {len(train_data)}, expert_data: {len(expert_data)}")

    classifier, _ = FileUtils.policy_from_checkpoint(
        ckpt_path=args.vae_path, device=device, verbose=True
    )
    classifier = classifier.policy  # bypass the rollout class
    classifier.set_eval()

    # obs key is a dict: dict_keys(['object', 'robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos'])
    #  actions is a ndarray with shape (1,7)

    if args.embedding == "state":
        train_states, train_actions, val_states, val_actions = [], [], [], []
        print("Preparing states and actions of train dataset")
        for data in tqdm(train_data):
            train_actions.append(data["actions"][0])
            train_states.append(
                np.concatenate([data["obs"][key].flatten() for key in data["obs"]])
            )

        print("Preparing states and actions of expert dataset")
        for data in tqdm(expert_data):
            val_actions.append(data["actions"][0])
            val_states.append(
                np.concatenate([data["obs"][key].flatten() for key in data["obs"]])
            )

        train_embedding, val_embedding = embed_state_action(
            train_actions, train_states, val_actions, val_states
        )
        # calculate_distance using train_embedding and val_embedding
        retrieval_score = retrieve_transitions(train_embedding, val_embedding)
    elif args.embedding == "vae":
        train_data.compute_own_embeddings(classifier)
        # print(train_data.offline_embeddings.shape) # (17780.135)
        expert_data.compute_own_embeddings(classifier)
        retrieval_score = retrieve_transitions(
            train_data.offline_embeddings, expert_data.offline_embeddings
        )
    elif args.embedding == "vae_image":
        train_data.compute_own_embeddings_image(classifier)
        # print(train_data.offline_embeddings.shape) # (17780.135)
        expert_data.compute_own_embeddings_image(classifier)
        retrieval_score = retrieve_transitions(
            train_data.offline_embeddings, expert_data.offline_embeddings
        )
    elif args.embedding == "optical_flow":
        train_data.compute_optical_flow_embeddings(classifier)
        expert_data.compute_optical_flow_embeddings(classifier)
        retrieval_score = retrieve_transitions(
            train_data.offline_embeddings, expert_data.offline_embeddings
        )
    elif args.embedding == "action":
        train_data.compute_action_embeddings(classifier)
        expert_data.compute_action_embeddings(classifier)
        retrieval_score = retrieve_transitions(
            train_data.offline_embeddings, expert_data.offline_embeddings
        )

    np.save(f"{args.save_path}/retrieval_{args.save_name}.npy", retrieval_score)


def main(args):
    if args.config is not None:
        ext_cfg = json.load(open(args.config, "r"))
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
        dataset_path=config.train.data, all_obs_keys=config.all_obs_keys, verbose=True
    )

    config.lock()
    res_str = "finished run successfully!"
    try:
        calculate_retrieval(args, config, shape_meta, device=device)
    except Exception as e:
        res_str = "run failed with error:\n{}\n\n{}".format(e, traceback.format_exc())
    print(res_str)


if __name__ == "__main__":
    args = parse_arguments()
    main(args)