import h5py
import numpy as np
import os
import argparse
import cv2
from tqdm import tqdm

def filter_dataset_by_influence_score(hdf5_path, influence_score_path, output_path, num_demos=100, save_video=True, select_highest=False):
    """
    Filter HDF5 dataset to keep only the demos with the highest or lowest influence scores.
    
    Args:
        hdf5_path: Path to the input HDF5 file
        influence_score_path: Path to the influence score file
        output_path: Path to save the filtered HDF5 file
        num_demos: Number of demos to keep (default: 100)
        save_video: Whether to save visualization of images as MP4 (default: True)
        select_highest: If True, select demos with highest scores; if False, select demos with lowest scores
    """
    # Load the HDF5 file
    hdf5_file = h5py.File(hdf5_path, "r")
    
    # Get all demos and sort them
    demos = list(hdf5_file["data"].keys())
    inds = np.argsort([int(elem[5:]) for elem in demos])
    demos = [demos[i] for i in inds]
    
    # Load influence scores
    rapid_datainf = np.load(influence_score_path)
    
    # Calculate average influence score for each demo
    rapid_datainf_trajectory = []
    start_index = 0
    
    for demo in demos:
        demo_size = hdf5_file["data"][demo].attrs["num_samples"]
        rapid_datainf_trajectory.append(rapid_datainf[start_index:start_index+demo_size])
        start_index += demo_size
    
    # Calculate mean influence score for each demo
    rapid_datainf_trajectory = np.array([np.mean(datainf_array) for datainf_array in rapid_datainf_trajectory])
    
    # Get indices of demos with highest or lowest influence scores
    if select_highest:
        score_indices = np.argsort(rapid_datainf_trajectory)[-num_demos:]  # Highest scores
        score_indices = score_indices[::-1]  # Reverse to get descending order
    else:
        score_indices = np.argsort(rapid_datainf_trajectory)[:num_demos]  # Lowest scores
        
    selected_demos = [demos[i] for i in score_indices]
    
    # Create a new HDF5 file with only the selected demos
    output_file = h5py.File(output_path, "w")
    
    # Copy attributes from the original file
    for attr_name, attr_value in hdf5_file.attrs.items():
        output_file.attrs[attr_name] = attr_value
    
    # Create data group
    data_group = output_file.create_group("data")
    
    # Copy environment metadata if available
    if "env_args" in hdf5_file["data"].attrs:
        data_group.attrs["env_args"] = hdf5_file["data"].attrs["env_args"]
    
    # Copy selected demos to the new file
    total_samples = 0
    for demo_idx, demo in enumerate(selected_demos):
        # Create a new demo group
        new_demo_key = f"demo_{demo_idx}"
        demo_group = data_group.create_group(new_demo_key)
        
        # Copy all attributes
        for attr_name, attr_value in hdf5_file["data"][demo].attrs.items():
            demo_group.attrs[attr_name] = attr_value
        
        # Copy all datasets
        for key, dataset in hdf5_file["data"][demo].items():
            if isinstance(dataset, h5py.Dataset):
                # For regular datasets, copy directly
                demo_group.create_dataset(key, data=dataset[:])
            elif isinstance(dataset, h5py.Group):
                # For groups (like obs), create a new group
                group = demo_group.create_group(key)
                
                # Copy all datasets in the group
                for subkey, subdataset in dataset.items():
                    if isinstance(subdataset, h5py.Dataset):
                        group.create_dataset(subkey, data=subdataset[:])
                    elif isinstance(subdataset, h5py.Group):
                        # Handle nested groups if any
                        subgroup = group.create_group(subkey)
                        for nested_key, nested_dataset in subdataset.items():
                            if isinstance(nested_dataset, h5py.Dataset):
                                subgroup.create_dataset(nested_key, data=nested_dataset[:])
        
        # Update total samples
        total_samples += demo_group.attrs["num_samples"]
    
    # Set total samples attribute
    data_group.attrs["total"] = total_samples
    
    # Close the files
    hdf5_file.close()
    output_file.close()
    
    score_type = "highest" if select_highest else "lowest"
    print(f"Filtered dataset saved to {output_path}")
    print(f"Selected {len(selected_demos)} demos with {score_type} influence scores")
    print(f"Total samples: {total_samples}")
    
    # Save visualization of images as MP4
    if save_video:
        save_visualizations(output_path, selected_demos, output_path.replace('.hdf5', '_visualizations'))

def save_visualizations(hdf5_path, selected_demos, output_dir):
    """
    Save visualization of all image datasets as MP4 files.
    
    Args:
        hdf5_path: Path to the filtered HDF5 file
        selected_demos: List of selected demos
        output_dir: Directory to save the MP4 files
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Open the filtered HDF5 file
    hdf5_file = h5py.File(hdf5_path, "r")
    
    # Get the first demo to find image datasets
    demo_keys = list(hdf5_file["data"].keys())
    if not demo_keys:
        print("No demos found in the HDF5 file.")
        hdf5_file.close()
        return
        
    first_demo = demo_keys[0]
    demo_data = hdf5_file["data"][first_demo]
    
    # Find all datasets that contain "image" in their name
    image_datasets = []
    
    # Check direct datasets
    for name in demo_data.keys():
        if "image" in name.lower():
            image_datasets.append((name, demo_data[name]))
    
    # Check datasets in groups (like obs)
    for group_name, group in demo_data.items():
        if isinstance(group, h5py.Group):
            for name in group.keys():
                if "image" in name.lower():
                    image_datasets.append((f"{group_name}/{name}", group[name]))
    
    if not image_datasets:
        print("No image datasets found in the HDF5 file.")
        hdf5_file.close()
        return
    
    # Process each image dataset
    for image_path, _ in image_datasets:
        print(f"Processing {image_path}...")
        
        # Get the first frame to determine video dimensions
        if "/" in image_path:
            group_name, dataset_name = image_path.split("/")
            first_frame = hdf5_file["data"][first_demo][group_name][dataset_name][0]
        else:
            first_frame = hdf5_file["data"][first_demo][image_path][0]
            
        height, width = first_frame.shape[:2]
        
        # Create video writer
        output_video_path = os.path.join(output_dir, f"{image_path.replace('/', '_')}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = 10  # Frames per second
        video_writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
        
        # Process each demo
        for demo in tqdm(demo_keys, desc=f"Creating {image_path} visualization"):
            # Get images for this demo
            if "/" in image_path:
                group_name, dataset_name = image_path.split("/")
                images = hdf5_file["data"][demo][group_name][dataset_name][:]
            else:
                images = hdf5_file["data"][demo][image_path][:]
            
            # Add each frame to the video
            for frame in images:
                # Convert from BGR to RGB (if needed)
                if len(frame.shape) == 3 and frame.shape[2] == 3:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                else:
                    frame_rgb = frame
                    
                # Write the frame to the video
                video_writer.write(frame_rgb)
        
        # Release the video writer
        video_writer.release()
        
        print(f"Visualization for {image_path} saved to {output_video_path}")
    
    # Close the HDF5 file
    hdf5_file.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Filter HDF5 dataset by influence scores")
    parser.add_argument("--hdf5_path", type=str, required=True, help="Path to the input HDF5 file")
    parser.add_argument("--influence_score_path", type=str, required=True, help="Path to the influence score file")
    parser.add_argument("--output_path", type=str, required=True, help="Path to save the filtered HDF5 file")
    parser.add_argument("--num_demos", type=int, default=100, help="Number of demos to keep (default: 100)")
    parser.add_argument("--highest", action="store_true", help="Select demos with highest influence scores (default: lowest)")
    parser.add_argument("--no_video", action="store_true", help="Do not save visualization videos")
    
    args = parser.parse_args()
    
    filter_dataset_by_influence_score(
        args.hdf5_path,
        args.influence_score_path,
        args.output_path,
        args.num_demos,
        not args.no_video,
        args.highest
    )
