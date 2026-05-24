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
from robomimic.config import config_factory
from robomimic.algo import algo_factory, RolloutPolicy
from robomimic.utils.log_utils import PrintLogger, DataLogger, flush_warnings
from copy import copy
import h5py
import tqdm


def load_demo(hdf5_file):
    demos = list(hdf5_file["data"].keys())
    inds = np.argsort([int(elem[5:]) for elem in demos])
    demos = [demos[i] for i in inds]
    return demos


def unravel_index(score_trajectory):
    flat_scores = []
    original_indices = []

    for i, row in enumerate(score_trajectory):
        for j, val in enumerate(row):
            flat_scores.append(val)
            original_indices.append((i, j))  # Save original 2D index

    # Step 2: Sort based on scores
    sorted_index = np.argsort(flat_scores)
    sorted_original_indices = [original_indices[i] for i in sorted_index]

    index1, index2 = zip(*sorted_original_indices)
    return index1, index2


def copy_demo(src_demo_name, src_file, dst_demo_name, dst_group, timestep_index=None):
    """
    Copy a single demo (with name src_demo_name) from src_file to a new group in dst_group
    with name dst_demo_name, or append if the group already exists.
    """
    # print("In copy demo..!")
    src_grp = src_file["data"][src_demo_name]
    start_i = 0 if timestep_index is None else timestep_index[0]

    end_i = src_grp.attrs["num_samples"]
    if timestep_index is not None and timestep_index[1] != -1:
        end_i = timestep_index[1]

    # Get or create the destination group
    # print(dst_demo_name)
    # print(dst_group)
    if dst_demo_name in dst_group:
        # print("Appending... 0")
        ep_data_grp = dst_group[dst_demo_name]
    else:
        ep_data_grp = dst_group.create_group(dst_demo_name)

    # Copy or append datasets
    def append_or_create(name, data):
        data = np.array(data)
        if name in ep_data_grp:
            # Resize and append
            dataset = ep_data_grp[name]
            old_size = dataset.shape[0]
            new_size = old_size + data.shape[0]
            dataset.resize(new_size, axis=0)
            dataset[old_size:new_size] = data
        else:
            # Create new dataset with resizable maxshape
            ep_data_grp.create_dataset(
                name,
                data=data,
                maxshape=(None, *data.shape[1:]),  # Allow resizing along the first axis
            )

    append_or_create("actions", src_grp["actions"][start_i:end_i])
    append_or_create("rewards", src_grp["rewards"][start_i:end_i])
    append_or_create("dones", src_grp["dones"][start_i:end_i])
    try:
        append_or_create("states", src_grp["states"][start_i:end_i])
    except KeyError:
        print("Warning: 'states' not found in src_grp, skipping append_or_create.")

    # Copy or append observations
    for obs_key in src_grp["obs"].keys():
        append_or_create(f"obs/{obs_key}", src_grp["obs"][obs_key][start_i:end_i])
        append_or_create(
            f"next_obs/{obs_key}", src_grp["next_obs"][obs_key][start_i:end_i]
        )

    # Update attributes
    new_samples = end_i - start_i
    # assert new_samples == 1
    # print("new samples", new_samples)
    ep_data_grp.attrs["num_samples"] = ep_data_grp.attrs.get("num_samples", 0) + new_samples
    try:
        ep_data_grp.attrs["model_file"] = src_grp.attrs["model_file"]
    except KeyError:
        print("Warning: 'model_file' not found in src_grp, skipping append_or_create.")

    ep_data_grp.attrs["target"] = 1  # Update or keep existing metadata

    return new_samples

    
## converting this function would be easy
def compute_trajectory_level_score(hdf5_file, 
                                   score,
                                   num_segments=1,
                                   mode='mean'):
    score_trajectory = []
    start_index = 0
    demos = load_demo(hdf5_file)

    assert mode in ["mean"], "Only 'mean' mode is supported."

    for demo in demos:
        demo_size = hdf5_file["data"][demo].attrs["num_samples"]
        if num_segments == -1:
            len_segment = demo_size
            score_trajectory.append(score[start_index:start_index+demo_size])
        else:
            len_segment = demo_size // num_segments
            segment_scores = []
            for j in range(num_segments):
                segment_start = start_index + j * len_segment
                segment_end = segment_start + len_segment

                # Handle the case where the last segment might have extra timesteps
                if j == num_segments - 1:
                    segment_end = start_index + demo_size

                if mode == 'mean':
                    segment_score = np.mean(score[segment_start:segment_end])
                    segment_scores.append(segment_score)

            # Add the scores for this demo to the trajectory
            score_trajectory.append(segment_scores)
        start_index += demo_size

    # Convert to (T, N) format
    if num_segments != -1:
        score_trajectory = np.array(score_trajectory)
    return score_trajectory


def select_lowest_score_segments(
    hdf5_file, 
    score,  
    save_path,
    num_segments=1,
    num_samples=None,
    num_trajectory=None,
):
    # if num_segments -1, it means transition-wise sampling
    demos = load_demo(hdf5_file)
    score_trajectory = compute_trajectory_level_score(hdf5_file, 
                                                        score, 
                                                        num_segments=num_segments,
                                                        mode='mean')
    
    # Open the destination file, creating it if it doesn't exist
    data_writer = h5py.File(
        save_path, "a"
    )  # Use "a" to allow appending to an existing file
    if "data" not in data_writer:
        data_grp = data_writer.create_group("data")
    else:
        data_grp = data_writer["data"]

    # Ensure the "env_args" attribute is set, preserving existing values
    if "env_args" not in data_grp.attrs:
        data_grp.attrs["env_args"] = hdf5_file["data"].attrs["env_args"]

    # Calculate total samples including already existing data
    existing_total_samples = data_grp.attrs.get("total", 0)
    total_samples = existing_total_samples

    # Sort segments by their scores
    if num_segments != -1:
        sorted_index = np.argsort(score_trajectory.flatten())
        original_indices = np.unravel_index(sorted_index, score_trajectory.shape)
        index1, index2 = original_indices[0], original_indices[1]
    else:
        index1, index2 = unravel_index(score_trajectory)
    
    # don't do this when sampling transition-wise.
    if num_trajectory is not None:
        assert num_segments == 1
        index1 = index1[:num_trajectory]
        index2 = index2[:num_trajectory]

    print(len(index1))
    # data should have the structure of (demo, segment id)
    for i, (demo_idx, segment_idx) in enumerate(zip(index1, index2)):
        demo_name = demos[demo_idx]
        demo_size = hdf5_file["data"][demo_name].attrs["num_samples"]

        # Calculate the segment start and end
        len_segment = 1 if num_segments == -1 else demo_size // num_segments 
        segment_start = segment_idx * len_segment
        segment_end = segment_start + len_segment

        # Handle edge cases where the last segment may be shorter
        if segment_idx == num_segments - 1:
            segment_end = demo_size

        # Skip if this segment would exceed the desired number of expert samples
        if (
            num_samples is not None
            and (total_samples - existing_total_samples) + (segment_end - segment_start)
            > num_samples
        ):
            break

        # Copy the segment, ensuring the destination file handles existing data
        # print(f"{demo_name}{segment_idx}")
        time_indexes = [segment_start, segment_end]
        copied_samples = copy_demo(demo_name, hdf5_file, f"{demo_name}", data_grp, time_indexes)
        total_samples += copied_samples

    # Update the total samples attribute in the destination file
    data_grp.attrs["total"] = total_samples
    data_writer.close()

    print(
        f"Saved merged file with selected demos at: {save_path} (total samples: {total_samples})"
    )
    return


def merge_hdf5_files(hdf5_file1, hdf5_file2, save_path):
    with h5py.File(save_path, "w") as out_file:
        demos_file1 = load_demo(hdf5_file1)
        data_grp = out_file.create_group("data")

        data_attrs_1 = hdf5_file1["data"].attrs
        for attr_key in data_attrs_1.keys():
            data_grp.attrs[attr_key] = data_attrs_1[attr_key]

        total_samples = 0
        for demo_name in demos_file1:
            num_samples = copy_demo(demo_name, hdf5_file1, demo_name, data_grp)
            total_samples += num_samples

        demos_file2 = load_demo(hdf5_file2)
        offset = len(demos_file1) + 1

        for demo_name in demos_file2:
            idx2 = int(demo_name[5:])
            merged_demo_name = f"demo_{idx2 + offset}"
            num_samples = copy_demo(demo_name, hdf5_file2, merged_demo_name, data_grp)
            total_samples += num_samples

        data_grp.attrs["total"] = total_samples
        print(f"Merged file saved to: {save_path}. Total samples: {total_samples}")


def select_demos_and_save(
    input_file, n_demos, output_file_path, indexes=None, time_indexes=None
):
    with h5py.File(output_file_path, "w") as out_file:
        data_grp = out_file.create_group("data")
        in_data_attrs = input_file["data"].attrs
        for attr_key in in_data_attrs.keys():
            print(attr_key)
            print(in_data_attrs[attr_key])
            data_grp.attrs[attr_key] = in_data_attrs[attr_key]

        all_demos = load_demo(input_file)
        if indexes is None:
            selected_demos = all_demos[:n_demos]
        else:
            selected_demos = all_demos[indexes[0] : indexes[1]]

        total_samples = 0
        for i, demo_name in enumerate(selected_demos):
            if time_indexes is not None:
                num_samples = copy_demo(
                    demo_name, input_file, demo_name, data_grp, time_indexes[i]
                )
            else:
                num_samples = copy_demo(demo_name, input_file, demo_name, data_grp)
            total_samples += num_samples
        data_grp.attrs["total"] = total_samples

    print(
        f"Selected {len(selected_demos)} demos and saved to {output_file_path}. Total samples: {total_samples}"
    )
