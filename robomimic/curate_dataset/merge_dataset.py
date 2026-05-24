import argparse
import numpy as np
import os
import h5py
import robomimic.curate_dataset.utils as utils


HOME_DIR = os.environ["IF_BC_PLUS"]
SCORE_DIR = f"{HOME_DIR}/logs/scores"
DATASET_DIR = f"{HOME_DIR}/logs/dataset"


def parse_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data1",
        default="",
    )
    parser.add_argument(
        "--data2", default=""
    )
    parser.add_argument(
        "--save_path", default="", type=str
    )

    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_arguments()
    hdf5_file1 = h5py.File(args.data1, "r")
    hdf5_file2 = h5py.File(args.data2, "r")

    utils.merge_hdf5_files(hdf5_file1, hdf5_file2, args.save_path)
