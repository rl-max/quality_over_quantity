import argparse
import torch
import os
import h5py
from gmflow.gmflow.gmflow import GMFlow
from torch.nn import functional as F
import numpy as np
from tqdm import tqdm


def create_optical_flow_hdf5(model, device, inference_size, output_path, dataset):
    """
    Calculate optical flow for each demo in the dataset and create a new HDF5 file
    with the optical flow data added as a new observation.
    
    Args:
        model: GMFlow model for calculating optical flow
        device: torch device (cuda or cpu)
        inference_size: size to use for inference [height, width]
        output_path: path to save the new HDF5 file
        dataset: original HDF5 dataset
    """
    # Load demos from the dataset
    demos = list(dataset['data'].keys())  # This should get all demo_XX keys
    print(f"Found {len(demos)} demos in the dataset")
    
    # Create a new HDF5 file for saving the data with optical flow
    with h5py.File(output_path, "w") as f_out:
        # Copy root level metadata and attributes
        for key, value in dataset.attrs.items():
            f_out.attrs[key] = value
            
        # Copy all top-level groups and their metadata
        for group_name, group in dataset.items():
            if isinstance(group, h5py.Group):
                new_group = f_out.create_group(group_name)
                # Copy group attributes
                for key, value in group.attrs.items():
                    new_group.attrs[key] = value
        
        # Get data group (already created in the previous step)
        data_grp = f_out['data']
        
        # Process each demo
        for demo_name in tqdm(demos):
            print(f"Processing {demo_name}...")
            
            # Create demo group
            demo_grp = data_grp.create_group(demo_name)
            # Copy demo attributes
            for key, value in dataset['data'][demo_name].attrs.items():
                demo_grp.attrs[key] = value
            
            # Get number of samples in this demo
            num_samples = dataset['data'][demo_name].attrs['num_samples']
            
            # Process each item in the demo
            for key, item in dataset['data'][demo_name].items():
                if key not in ['obs', 'next_obs']:
                    # Copy non-observation data directly
                    dataset_copy = demo_grp.create_dataset(key, data=item[()])
                    # Copy dataset attributes
                    for attr_key, attr_value in item.attrs.items():
                        dataset_copy.attrs[attr_key] = attr_value
                else:
                    # Create observation group
                    obs_grp = demo_grp.create_group(key)
                    # Copy observation group attributes
                    for attr_key, attr_value in item.attrs.items():
                        obs_grp.attrs[attr_key] = attr_value
                    
                    # Copy all observation data
                    for subkey, subitem in item.items():
                        dataset_copy = obs_grp.create_dataset(subkey, data=subitem[()])
                        # Copy sub-dataset attributes
                        for attr_key, attr_value in subitem.attrs.items():
                            dataset_copy.attrs[attr_key] = attr_value
            
            # Calculate optical flow for this demo
            # First, get image data (assuming 'agentview_image' is the key for images)
            image_key = 'agentview_image'  # Change this if your dataset uses a different key
            
            # Check if the image key exists in both obs and next_obs
            if (image_key in dataset['data'][demo_name]['obs'] and 
                image_key in dataset['data'][demo_name]['next_obs']):
                
                # Get image data
                images = dataset['data'][demo_name]['obs'][image_key][()]
                future_images = dataset['data'][demo_name]['next_obs'][image_key][()]
                
                # Process batches of images (to avoid memory issues)
                batch_size = 32  # Adjust based on your GPU memory
                all_flows = []
                
                for i in range(0, num_samples, batch_size):
                    batch_end = min(i + batch_size, num_samples)
                    batch_size_actual = batch_end - i
                    
                    if batch_size_actual <= 0:
                        continue
                    
                    # Prepare images for the model
                    image_batch = torch.from_numpy(images[i:batch_end]).float().permute(0, 3, 1, 2).to(device)
                    future_image_batch = torch.from_numpy(future_images[i:batch_end]).float().permute(0, 3, 1, 2).to(device)
                    # the shape of image_batch is [B, 3, H, W]
                    # the shape of future_image_batch is [B, 3, H, W]
                    assert image_batch.shape[1] == 3, f"Image batch shape: {image_batch.shape}"
                    assert future_image_batch.shape[1] == 3, f"Future image batch shape: {future_image_batch.shape}"
                    
                    # Original image size
                    ori_size = [image_batch.shape[2], image_batch.shape[3]]
                    
                    # Resize images if needed
                    if ori_size != inference_size:
                        image_batch = F.interpolate(
                            image_batch, size=inference_size, mode='bilinear', align_corners=True
                        )
                        future_image_batch = F.interpolate(
                            future_image_batch, size=inference_size, mode='bilinear', align_corners=True
                        )
                    
                    # Calculate optical flow
                    with torch.no_grad():
                        results_dict = model(
                            image_batch, future_image_batch,
                            attn_splits_list=[2], 
                            corr_radius_list=[-1], 
                            prop_radius_list=[-1], 
                            pred_bidir_flow=False
                        )
                    
                    # Get flow prediction
                    flow_pr = results_dict['flow_preds'][-1]  # [B, 2, H, W]
                    
                    # Resize flow back to original size if needed
                    if ori_size != inference_size:
                        flow_pr = F.interpolate(flow_pr, size=ori_size, mode='bilinear', align_corners=True)
                        flow_pr[:, 0] = flow_pr[:, 0] * ori_size[1] / inference_size[1]
                        flow_pr[:, 1] = flow_pr[:, 1] * ori_size[0] / inference_size[0]
                    
                    # Convert to numpy and change dimensions to [B, H, W, 2]
                    batch_flows = flow_pr.permute(0, 2, 3, 1).cpu().numpy()
                    all_flows.append(batch_flows)
                
                # Combine all batches
                if all_flows:
                    all_flows = np.concatenate(all_flows, axis=0)
                    print(f"All flows shape: {all_flows.shape}")
                    # Add optical flow to obs group
                    f_out['data'][demo_name]['obs'].create_dataset('optical_flow', data=all_flows)
                    print(f"Added optical flow with shape {all_flows.shape} to {demo_name}")
                else:
                    print(f"Warning: No valid batches for {demo_name}")
            else:
                print(f"Warning: Image key '{image_key}' not found in {demo_name}, skipping optical flow calculation")
    
    print(f"Optical flow data saved to {output_path}")


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="logs/datasets/can/ph/can_placing_0_10_v141.hdf5")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    
    # Determine output path
    output_path = args.data_dir.replace('.hdf5', f'_optical_flow.hdf5')
    
    # Check if output file already exists
    if os.path.exists(output_path):
        print(f"Dataset already exists at {output_path}")
    else:
        # load GMFLow model
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = GMFlow(feature_channels=128,
                        num_scales=1,
                        upsample_factor=8,
                        num_head=1,
                        attention_type='swin',
                        ffn_dim_expansion=4,
                        num_transformer_layers=6,
                        ).to(device)
        checkpoint = torch.load('gmflow/pretrained/gmflow_sintel-0c07dcb3.pth')
        weights = checkpoint['model'] if 'model' in checkpoint else checkpoint
        model.load_state_dict(weights)
        model.eval()
        
        inference_size = [480, 480]

        # load the dataset
        dataset = h5py.File(args.data_dir, 'r')
        
        create_optical_flow_hdf5(model, device, inference_size, output_path, dataset)