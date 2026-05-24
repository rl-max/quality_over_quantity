import argparse
import numpy as np
import os
import h5py
import robomimic.curate_dataset.utils as utils


def parse_arguments():
    parser = argparse.ArgumentParser()
    # Experiment
    parser.add_argument('--train_data', default="")
    
    parser.add_argument('--num_samples', default=None, type=int)
    parser.add_argument('--num_trajectory', default=None, type=int)
    parser.add_argument('--num_segments', default=-1, type=int)

    parser.add_argument('--score', default="")

    parser.add_argument('--device', default="", type=str)
    parser.add_argument('--save_path', default="", type=str)

    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_arguments()
    score = np.load(args.score)
    hdf5_file = h5py.File(args.train_data, "r")

    utils.select_lowest_score_segments(hdf5_file, 
                                        score, 
                                        args.save_path, 
                                        num_segments=args.num_segments,
                                        num_samples=args.num_samples,
                                        num_trajectory=args.num_trajectory)