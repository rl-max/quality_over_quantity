"""
The main script for evaluating a policy in an environment.

Args:
    agent (str): path to saved checkpoint pth file

    horizon (int): if provided, override maximum horizon of rollout from the one
        in the checkpoint

    env (str): if provided, override name of env from the one in the checkpoint,
        and use it for rollouts

    render (bool): if flag is provided, use on-screen rendering during rollouts

    video_path (str): if provided, render trajectories to this video file path

    video_skip (int): render frames to a video every @video_skip steps

    camera_names (str or [str]): camera name(s) to use for rendering on-screen or to video

    dataset_path (str): if provided, an hdf5 file will be written at this path with the
        rollout data

    dataset_obs (bool): if flag is provided, and @dataset_path is provided, include
        possible high-dimensional observations in output dataset hdf5 file (by default,
        observations are excluded and only simulator states are saved).

    seed (int): if provided, set seed for rollouts

Example usage:

    # Evaluate a policy with 50 rollouts of maximum horizon 400 and save the rollouts to a video.
    # Visualize the agentview and wrist cameras during the rollout.

    python run_trained_agent.py --agent /path/to/model.pth \
        --n_rollouts 50 --horizon 400 --seed 0 \
        --video_path /path/to/output.mp4 \
        --camera_names agentview robot0_eye_in_hand

    # Write the 50 agent rollouts to a new dataset hdf5.

    python run_trained_agent.py --agent /path/to/model.pth \
        --n_rollouts 50 --horizon 400 --seed 0 \
        --dataset_path /path/to/output.hdf5 --dataset_obs

    # Write the 50 agent rollouts to a new dataset hdf5, but exclude the dataset observations
    # since they might be high-dimensional (they can be extracted again using the
    # dataset_states_to_obs.py script).

    python run_trained_agent.py --agent /path/to/model.pth \
        --n_rollouts 50 --horizon 400 --seed 0 \
        --dataset_path /path/to/output.hdf5
"""

import argparse
import json
import h5py
import imageio
import numpy as np
from copy import deepcopy
import cv2

import torch
from collections import OrderedDict

import robomimic
from tqdm import tqdm
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.torch_utils as TorchUtils
import robomimic.utils.tensor_utils as TensorUtils
import robomimic.utils.train_utils as TrainUtils
import robomimic.utils.obs_utils as ObsUtils
import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.log_utils as LogUtils
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.obs_utils as ObsUtils
from robomimic.envs.env_base import EnvBase
from robomimic.algo import RolloutPolicy
from robomimic.envs.wrappers import EnvWrapper
from robomimic.config import config_factory



def extract_last_frame(stacked_obs_dict):
    """
    Extract the last frame (index -1) from each key's stacked observation.

    Args:
        stacked_obs_dict (dict): Dictionary with values of shape (10, ...)

    Returns:
        dict: Dictionary with values of shape (...) corresponding to the last frame
    """
    return {k: v[-1] for k, v in stacked_obs_dict.items()}


def rollout(
        idx,
        policy,
        env,
        horizon,
        render=False,
        # video_writer=None,
        video_skip=5,
        return_obs=False,
        camera_names=None,
        noise_start_step=0,
        noise_end_step=200,
):
    """
    Helper function to carry out rollouts. Supports on-screen rendering, off-screen rendering to a video,
    and returns the rollout trajectory.

    Args:
        policy (instance of RolloutPolicy): policy loaded from a checkpoint
        env (instance of EnvBase): env loaded from a checkpoint or demonstration metadata
        horizon (int): maximum horizon for the rollout
        render (bool): whether to render rollout on-screen
        video_writer (imageio writer): if provided, use to write rollout to video
        video_skip (int): how often to write video frames
        return_obs (bool): if True, return possibly high-dimensional observations along the trajectoryu.
            They are excluded by default because the low-dimensional simulation states should be a minimal
            representation of the environment.
        camera_names (list): determines which camera(s) are used for rendering. Pass more than
            one to output a video with multiple camera views concatenated horizontally.

    Returns:
        stats (dict): some statistics for the rollout - such as return, horizon, and task success
        traj (dict): dictionary that corresponds to the rollout trajectory
    """
    assert isinstance(env, EnvBase) or isinstance(env, EnvWrapper)
    assert isinstance(policy, RolloutPolicy)
    assert not (render and (video_writer is not None))

    policy.start_episode()
    obs = env.reset()
   
    state_dict = env.get_state()

    # hack that is necessary for robosuite tasks for deterministic action playback
    obs = env.reset_to(state_dict)

    results = {}
    video_count = 0  # video frame counter
    total_reward = 0.0
    video_buffer = []
    traj = dict(
        actions=[], rewards=[], dones=[], states=[], initial_state_dict=state_dict
    )
    if return_obs:
        # store observations too
        traj.update(dict(obs=[], next_obs=[]))
    try:
        for step_i in range(horizon):
            if step_i >= noise_start_step and step_i <= noise_end_step:
                noise = np.random.randn(7) * 0.5
                noise = np.clip(
                    noise,
                    -1.0,
                    1.0,
                )
                noise[-1] = -1
            else:
                noise = np.zeros(7)

            # noise = np.array([0, 0, 0, 1])
            # get action from policy

            act = policy(ob=obs)
            act = np.clip(act + noise, -1, 1)

            # act = np.concatenate([act[:3], [0, 0, 0], act[-1:]])
            # print(act[-1:])

            # play action
            next_obs, r, done, _ = env.step(act)

            # compute reward
            total_reward += r
            success = env.is_success()["task"]

            # visualization
            if render:
                env.render(mode="human", camera_name=camera_names[0])
            # if video_writer is not None:
            if video_count % video_skip == 0:
                video_img = []
                for cam_name in camera_names:
                    frame = env.render(
                        mode="rgb_array",
                        height=512,
                        width=512,
                        camera_name=cam_name,
                    )

                    # Ensure frame is uint8 and RGB->BGR for OpenCV
                    frame = frame.astype(np.uint8)
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

                    # Overlay current step number on frame
                    text = f"idx: {idx}, Step: {step_i + 1}"
                    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                                1, (255, 255, 255), 2, cv2.LINE_AA)

                    # Convert back BGR->RGB if necessary (depends on your video_writer expectations)
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                    video_img.append(frame)

                video_img = np.concatenate(video_img, axis=1)  # concatenate horizontally
                video_buffer.append(video_img)
            video_count += 1
            # print(obs)
            # collect transition
            traj["actions"].append(act)
            traj["rewards"].append(r)
            traj["dones"].append(done)
            traj["states"].append(state_dict["states"])
            if return_obs:
                # Note: We need to "unprocess" the observations to prepare to write them to dataset.
                #       This includes operations like channel swapping and float to uint8 conversion
                #       for saving disk space.
                traj["obs"].append(extract_last_frame(ObsUtils.unprocess_obs_dict(obs)))
                traj["next_obs"].append(extract_last_frame(ObsUtils.unprocess_obs_dict(next_obs)))

            # break if done or if success
            if done or success:
                break

            # update for next iter
            obs = deepcopy(next_obs)
            state_dict = env.get_state()

    except env.rollout_exceptions as e:
        print("WARNING: got rollout exception {}".format(e))

    stats = dict(Return=total_reward, Horizon=(step_i + 1), Success_Rate=float(success))

    if return_obs:
        # convert list of dict to dict of list for obs dictionaries (for convenient writes to hdf5 dataset)
        traj["obs"] = TensorUtils.list_of_flat_dict_to_dict_of_list(traj["obs"])
        traj["next_obs"] = TensorUtils.list_of_flat_dict_to_dict_of_list(
            traj["next_obs"]
        )

    # list to numpy array
    for k in traj:
        if k == "initial_state_dict":
            continue
        if isinstance(traj[k], dict):
            for kp in traj[k]:
                traj[k][kp] = np.array(traj[k][kp])
        else:
            traj[k] = np.array(traj[k])

    return stats, traj, video_buffer


def run_trained_agent(args):
    assert not (args.render and args.video_path is not None)

    if args.render:
        assert len(args.camera_names) == 1

    ckpt_path = args.agent

    if args.config:
        with open(args.config, "r") as f:
            ext_cfg = json.load(f)
        config = config_factory(ext_cfg["algo_name"])
        with config.values_unlocked():
            config.update(ext_cfg)
    else:
        config = config_factory(args.algo)

    ObsUtils.initialize_obs_utils_with_config(config)

    env_meta = FileUtils.get_env_metadata_from_dataset(config.train.data)
    env_meta['env_kwargs']["reward_shaping"] = args.reward_shaping

    shape_meta = FileUtils.get_shape_metadata_from_dataset(
        dataset_path=config.train.data,
        all_obs_keys=config.all_obs_keys,
        verbose=True
    )

    config.lock()
    device = TorchUtils.get_torch_device("cuda:0")

    policy, ckpt_dict = FileUtils.policy_from_checkpoint(
        ckpt_path=ckpt_path,
        device=device,
        verbose=True
    )

    rollout_horizon = args.horizon or config.experiment.rollout.horizon

    print(env_meta["env_name"],)
    print(env_meta["env_name"], "env_name")
    env = EnvUtils.create_env_from_metadata(
        env_meta=env_meta,
        env_name=env_meta["env_name"],
        render=False,
        render_offscreen=config.experiment.render_video,
        use_image_obs=shape_meta["use_images"],
        use_depth_obs=shape_meta["use_depths"],
    )

    env = EnvUtils.wrap_env_from_config(env, config=config)

    if args.seed:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    video_writer = None
    if args.video_path:
        video_writer = imageio.get_writer(args.video_path, fps=20)

    total_samples = 0
    n_succ_traj = 0

    # Use context manager for safely handling HDF5 file

    if args.dataset_path:
        with h5py.File(args.dataset_path, "w") as data_writer:
            data_grp = data_writer.create_group("data")

            for i in tqdm(range(args.n_rollouts), desc="Rollouts"):
                noise_start_step = int(np.random.uniform(0, 350))
                noise_size = int(np.random.randint(0, 10))
                noise_end_step = noise_start_step + noise_size
                
                # noise_start_step, noise_end_step = np.sort(np.random.randint(0, 101, size=2))
                stats, traj, video_buffer = rollout(
                    idx=n_succ_traj,
                    policy=policy,
                    env=env,
                    horizon=rollout_horizon,
                    render=args.render,
                    # video_writer=None,  # CRITICAL: set None here!
                    video_skip=args.video_skip,
                    return_obs=args.dataset_obs,
                    camera_names=args.camera_names,
                    noise_start_step=noise_start_step,
                    noise_end_step=noise_end_step,
                )

                ep_grp = data_grp.create_group(f"demo_{i}")
                ep_grp.create_dataset("actions", data=traj["actions"])
                ep_grp.create_dataset("states", data=traj["states"])
                ep_grp.create_dataset("rewards", data=traj["rewards"])
                ep_grp.create_dataset("dones", data=traj["dones"])
                ep_grp.create_dataset("noise_idx", data=np.array([noise_start_step, noise_end_step]))

                if args.dataset_obs:
                    for k, v in traj["obs"].items():
                        ep_grp.create_dataset(f"obs/{k}", data=v)
                    for k, v in traj["next_obs"].items():
                        ep_grp.create_dataset(f"next_obs/{k}", data=v)

                ep_grp.attrs["num_samples"] = len(traj["actions"])
                total_samples += len(traj["actions"])

                max_reward = traj['rewards'].max()
                print(
                    f"rollout {i}: step: {len(traj['actions'])}, max_reward: {max_reward}, noise: {noise_start_step}, {noise_end_step}")

                # mid_fail = max_reward > 0.1 and max_reward < 1.0
                # long_success = max_reward > 0.99 and len(traj['actions']) >= 140
                success = max_reward > 0.99
                print(n_succ_traj, "n_succ_traj!!")
                if success:
                    n_succ_traj += 1
                # if mid_fail or long_success:
                #     n_subopt_traj += 1
                #     noise_start_step += 5
                #     print("n_subopt_traj ", n_subopt_traj)
                #
                #     # Only write video frames if reward > 0.1
                #     if args.video_path:
                #         if 'video_writer' not in locals():
                #             video_writer = imageio.get_writer(args.video_path, fps=20)
                #         for frame in video_buffer:
                #             video_writer.append_data(frame)

                if n_succ_traj == args.n_succ_rollouts:
                    print("done")
                    break

            data_grp.attrs["total"] = total_samples
            data_grp.attrs["env_args"] = json.dumps(env.serialize(), indent=4)

    if video_writer:
        video_writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # Path to trained model
    parser.add_argument(
        "--agent",
        type=str,
        required=True,
        help="path to saved checkpoint pth file",
    )

    parser.add_argument(
        "--config",
        type=str,
        default="",
        help="(optional) path to a config json that will be used to override the default settings. \
            If omitted, default settings are used. This is the preferred way to run experiments.",
    )

    # number of rollouts
    parser.add_argument(
        "--n_rollouts",
        type=int,
        default=200,
        help="number of rollouts",
    )

    parser.add_argument(
        "--n_succ_rollouts",
        type=int,
        default=100,
        help="number of rollouts",
    )

    # maximum horizon of rollout, to override the one stored in the model checkpoint
    parser.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="(optional) override maximum horizon of rollout from the one in the checkpoint",
    )

    # Env Name (to override the one stored in model checkpoint)
    parser.add_argument(
        "--env",
        type=str,
        default=None,
        help="(optional) override name of env from the one in the checkpoint, and use\
            it for rollouts",
    )

    # Whether to render rollouts to screen
    parser.add_argument(
        "--render",
        action="store_true",
        help="on-screen rendering",
    )

    # Dump a video of the rollouts to the specified path
    parser.add_argument(
        "--video_path",
        type=str,
        default=None,
        help="(optional) render rollouts to this video file path",
    )

    # How often to write video frames during the rollout
    parser.add_argument(
        "--video_skip",
        type=int,
        default=5,
        help="render frames to video every n steps",
    )

    # camera names to render
    parser.add_argument(
        "--camera_names",
        type=str,
        nargs="+",
        default=["agentview"],
        help="(optional) camera name(s) to use for rendering on-screen or to video",
    )

    # If provided, an hdf5 file will be written with the rollout data
    parser.add_argument(
        "--dataset_path",
        type=str,
        default=None,
        help="(optional) if provided, an hdf5 file will be written at this path with the rollout data",
    )

    # If True and @dataset_path is supplied, will write possibly high-dimensional observations to dataset.
    parser.add_argument(
        "--dataset_obs",
        action="store_true",
        help="include possibly high-dimensional observations in output dataset hdf5 file (by default,\
            observations are excluded and only simulator states are saved)",
    )

    # for seeding before starting rollouts
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="(optional) set seed for rollouts",
    )

    parser.add_argument(
        "--reward_shaping",
        action="store_true",
        help="",
    )

    args = parser.parse_args()
    run_trained_agent(args)