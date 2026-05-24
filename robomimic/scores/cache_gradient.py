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
from tqdm import tqdm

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


class RapidGrad:
    def __init__(self, shuffle_lambda, filepath, device, seed=42):
        self.is_init = False
        self.D = None
        self.K = None
        self.random_mat = None
        self.M = 1
        self.shuffle_lambda = shuffle_lambda
        self.perm_mat_list = []
        self.perm_dim_list = []
        self.filepath = filepath
        self.device = device
        self.seed = seed

    def __call__(self, vec, K):
        if self.is_init == False:
            print("Creating random and shuffling matrices. It may take a few minutes.")
            D = len(vec)
            self.init(D)
        for i, (dim, perm_mat) in enumerate(
            zip(self.perm_dim_list, self.perm_mat_list)
        ):
            if i % 2 == 0:
                vec = vec.reshape((dim, -1))
                vec = vec[perm_mat, :]
            else:
                vec = vec.reshape((-1, dim))
                vec = vec[:, perm_mat]
        vec = vec.reshape((-1))
        vec = vec * self.random_mat

        if isinstance(K, list):
            vec_list = []
            for k in K:
                step = self.D // k
                vec_list.append(torch.sum(vec.reshape((-1, step)), axis=1))
            return vec_list
        else:
            step = self.D // K
            vec = torch.sum(vec.reshape((-1, step)), axis=1)
            return vec

    def init(self, D):
        self.is_init = True
        np.random.seed(self.seed)
        self.D = D
        self.file_name = os.path.join(
            self.filepath,
            f"RapidGrad_D{self.D}_n{self.shuffle_lambda}_seed{self.seed}.obj",
        )
        if not self.load():
            self.create_random_mat(D)
            self.create_perm_mat(D)
            self.save()
        self.random_mat = (
            torch.from_numpy(self.random_mat).to(dtype=torch.float16).to(self.device)
        )

    def create_random_mat(self, D):
        self.random_mat = np.random.randint(0, 2, (D,), dtype=np.int8)
        self.random_mat[self.random_mat < 1e-8] = -1

    def create_perm_mat(self, D):
        lt = []
        while D != 1:
            for i in range(2, int(D + 1)):
                if D % i == 0:
                    lt.append(i)
                    D = D / i
                    break
        for _ in tqdm(range(self.shuffle_lambda)):
            x = np.random.randint(len(lt) // 4, len(lt) // 2 + 1)
            np.random.shuffle(lt)
            dim = np.prod(lt[:x], dtype=np.longlong)
            self.perm_dim_list.append(dim)
            self.perm_mat_list.append(np.random.permutation(dim))

    def save(self):
        if os.path.exists(self.file_name):
            return
        with open(self.file_name, "wb") as f:
            pickle.dump(self, f)

    def load(self):
        if not os.path.exists(self.file_name):
            return False
        with open(self.file_name, "rb") as f:
            new_obj = pickle.load(f)
        device = self.device
        self.__dict__ = copy(new_obj.__dict__)
        self.device = device
        return True


def pad(x, K):
    D = len(x)
    new_D = ((D - 1) // K + 1) * K
    x = F.pad(x, (0, new_D - D), "constant", 0)
    return x


def squeeze_tensor_element(d):
    if isinstance(d, dict):
        return {k: squeeze_tensor_element(v) for k, v in d.items()}
    elif isinstance(d, torch.Tensor):
        return d.squeeze(0)
    else:
        return d
    

def cache_and_save_gradient(
    model,
    model_path,
    obs_normalization_stats,
    dataset,
    K=2**12,
    seed=42,
    shuffle_lambda=100,
    device="cuda",
    save_name="rapid_grad_val_test.pt",
    use_layers=None,
    normalize=True,
):
    print("*"*50, f"Normalize: {normalize}", "*"*50)
    dataloader = DataLoader(
        dataset, batch_size=1, shuffle=False
    )  # shuffle is set to False
    save_grad = []
    
    for name, param in model.policy.nets["policy"].named_parameters():
        print(f"{name}: {param.shape}")

    oporp = RapidGrad(shuffle_lambda, model_path, device, seed)
    cnt = 0
    for batch in tqdm(dataloader):
        # print(batch["agentview_image"].shape)
        model.policy.nets["policy"].zero_grad()            
        total_params = sum(p.numel() for p in model.policy.nets["policy"].parameters())
        trainable_params = sum(
            p.numel()
            for p in model.policy.nets["policy"].parameters()
            if p.requires_grad
        )

        model.policy.process_batch_for_training(batch)
        batch = model.policy.postprocess_batch_for_training(
            batch, obs_normalization_stats=obs_normalization_stats
        )
        
        batch["goal_obs"] = None
        
        # batch = squeeze_tensor_element(batch)
       
        predictions = model.policy._forward_training(batch)
        # print("#" * 50)
        # print(predictions.device)
        # print("#" * 50)
        losses = model.policy._compute_losses(predictions, batch)
        """
        policy_grad_norms = TorchUtils.backprop_for_loss(
            net=model.policy.nets["policy"],
            optim=model.policy.optimizers["policy"],
            loss=losses["action_loss"],
        )
        """
        losses["action_loss"].backward()
        grad_list = []
        for k, v in model.policy.nets["policy"].named_parameters():
            if use_layers is None or any(layer in k for layer in use_layers):
                layer_grad = v.grad.reshape(-1)
                if normalize:
                    layer_grad = layer_grad / (layer_grad.norm() + 1e-8)  
                    
                grad_list.append(layer_grad)

        grad_vec = torch.cat(grad_list)
        grad_vec = pad(grad_vec, K)
        train_vecs = oporp(grad_vec, K).cpu()
        save_grad.append(train_vecs)
        cnt += 1
        
        del batch, predictions, losses, grad_list, grad_vec, train_vecs
        torch.cuda.empty_cache()

    print("before saving the gradient")
    torch.save(save_grad, f"{save_name}")
    print("after saving the gradient")

def cache_and_save_gradient_full(
    model,
    model_path,
    obs_normalization_stats,
    dataset,
    K=2**12,
    seed=42,
    shuffle_lambda=20,
    model_device="cuda:0",
    compute_device1="cuda:1",
    compute_device2="cuda:2",
    save_name="rapid_grad_val_test.pt",
    use_layers=None,
    batch_size=1,
    num_workers=4,
):
    """
    Cache and save gradients using multiple GPUs within a single process with threading.
    
    Args:
        model: The model to compute gradients for
        model_path: Path to save/load matrices for RapidGrad
        obs_normalization_stats: Observation normalization statistics
        dataset: Dataset to compute gradients for
        K: Compression factor for gradient vectors
        seed: Random seed for reproducibility
        shuffle_lambda: Parameter for RapidGrad shuffling
        model_device: Device to place the model on (e.g., "cuda:0")
        compute_device1: First device for gradient computation (e.g., "cuda:1")
        compute_device2: Second device for gradient computation (e.g., "cuda:2")
        save_name: Filename to save computed gradients
        use_layers: Filter to only include specific layers
        batch_size: Batch size for dataloader
        num_workers: Number of workers for dataloader
    """
    import threading
    import gc
    
    # Validate devices
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    
    device_count = torch.cuda.device_count()
    model_device_idx = int(model_device.split(':')[1])
    compute_device1_idx = int(compute_device1.split(':')[1])
    compute_device2_idx = int(compute_device2.split(':')[1])
    
    if max(model_device_idx, compute_device1_idx, compute_device2_idx) >= device_count:
        raise RuntimeError(f"Requested devices {model_device}, {compute_device1}, {compute_device2} but only {device_count} devices available")
    
    print(f"Using model device: {model_device}, compute devices: {compute_device1}, {compute_device2}")
    print(f"Total GPUs available: {device_count}")
    
    # Create dataloader
    dataloader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    save_grad = []

    # Initialize RapidGrad objects on different devices
    print(f"Initializing RapidGrad on devices {compute_device1} and {compute_device2}")
    oporp1 = RapidGrad(shuffle_lambda, model_path, compute_device1, seed)
    oporp2 = RapidGrad(shuffle_lambda, model_path, compute_device2, seed+1)
    
    # Print initial memory usage
    print("\nInitial GPU Memory Usage:")
    for i in range(device_count):
        print(f"GPU {i}: {torch.cuda.memory_allocated(i) / 1024**3:.2f}GB allocated, " 
              f"{torch.cuda.memory_reserved(i) / 1024**3:.2f}GB reserved")
    
    cnt = 0
    for batch_idx, batch in enumerate(tqdm(dataloader)):
        model.policy.nets["policy"].zero_grad()
        times = {}

        # Process batch for training
        start_time = time.time()
        model.policy.process_batch_for_training(batch)
        batch = model.policy.postprocess_batch_for_training(
            batch, obs_normalization_stats=obs_normalization_stats
        )
        times["batch_processing"] = time.time() - start_time
        
        # Forward pass and loss computation
        start_time = time.time()
        predictions = model.policy._forward_training(batch)
        losses = model.policy._compute_losses(predictions, batch)
        times["forward_pass"] = time.time() - start_time
        
        # Backward pass
        start_time = time.time()
        losses["action_loss"].backward()
        times["backward_pass"] = time.time() - start_time
        
        # Collect gradients
        start_time = time.time()
        grad_list = []
        for k, v in model.policy.nets["policy"].named_parameters():
            if use_layers is None or any(layer in k for layer in use_layers):
                if v.grad is not None:
                    grad_list.append(v.grad.reshape(-1))
        
        if not grad_list:
            print("Warning: No gradients found. Skipping batch.")
            continue
        times["gradient_collection"] = time.time() - start_time
        
        # Concatenate gradients on model device
        start_time = time.time()
        grad_vec = torch.cat(grad_list)
        times["concatenate"] = time.time() - start_time
        
        # Now we'll process the two halves in parallel using threading
        start_time = time.time()
        
        # Calculate the split point
        split_point = len(grad_vec) // 2
        
        # Create containers for results - using lists as they're mutable
        results = {'first': None, 'second': None}
        
        # Thread function for processing first half
        def process_first_half():
            try:
                # Move data to compute_device1
                first_half = grad_vec[:split_point].to(compute_device1)
                
                # Pad first half
                padded_first = pad(first_half, K)
                del first_half
                torch.cuda.empty_cache()
                
                # Compress first half using oporp1
                result = oporp1(padded_first, K)
                results['first'] = result
                
                # Clean up
                del padded_first
                torch.cuda.empty_cache()
            except Exception as e:
                print(f"Thread 1 Error: {str(e)}")
                # Re-raise to make sure the error is not silently ignored
                raise
        
        # Thread function for processing second half
        def process_second_half():
            try:
                # Move data to compute_device2
                second_half = grad_vec[split_point:].to(compute_device2)
                
                # Pad second half
                padded_second = pad(second_half, K)
                del second_half
                torch.cuda.empty_cache()
                
                # Compress second half using oporp2
                result = oporp2(padded_second, K)
                results['second'] = result
                
                # Clean up
                del padded_second
                torch.cuda.empty_cache()
            except Exception as e:
                print(f"Thread 2 Error: {str(e)}")
                # Re-raise to make sure the error is not silently ignored
                raise
        
        # Create the threads
        thread1 = threading.Thread(target=process_first_half)
        thread2 = threading.Thread(target=process_second_half)
        
        thread1.start()
        thread2.start()
        
        # Wait for both threads to complete
        thread1.join()
        thread2.join()
        
        # Check if both threads completed successfully
        if results['first'] is None or results['second'] is None:
            raise RuntimeError("One or both processing threads failed to produce a result")
        
        # Get the results
        compressed_first = results['first']
        compressed_second = results['second']
        
        # Move both results to CPU for merging
        compressed_first_cpu = compressed_first.cpu()
        compressed_second_cpu = compressed_second.cpu()
        
        # Free GPU memory
        del compressed_first, compressed_second, results
        torch.cuda.empty_cache()
        
        # Original vector no longer needed
        del grad_vec, grad_list
        torch.cuda.empty_cache()
        
        # Merge results on CPU
        if isinstance(compressed_first_cpu, list):
            # For list results (multiple K values)
            compressed_grads = []
            for cf, cs in zip(compressed_first_cpu, compressed_second_cpu):
                compressed_grads.append(torch.cat([cf, cs]))
        else:
            # For single K value
            compressed_grads = torch.cat([compressed_first_cpu, compressed_second_cpu])
        
        # Add to save_grad
        save_grad.append(compressed_grads)
        
        # Clean up
        del compressed_first_cpu, compressed_second_cpu
        times["compression"] = time.time() - start_time
        
        # Clean up batch data
        del batch, predictions, losses
        torch.cuda.empty_cache()
        
        # Print timing for this sample
        if batch_idx % 10 == 0:
            print(f"\nSample {batch_idx} timing:")
            for step, elapsed in times.items():
                print(f"  {step}: {elapsed:.4f}s")
            
            # Print total time for this sample
            total_time = sum(times.values())
            print(f"  Total: {total_time:.4f}s")
            
            # Print memory usage
            print(f"\nGPU Memory Usage after {batch_idx} batches:")
            for i in range(device_count):
                print(f"GPU {i}: {torch.cuda.memory_allocated(i) / 1024**3:.2f}GB allocated, " 
                    f"{torch.cuda.memory_reserved(i) / 1024**3:.2f}GB reserved")
        
        # Force garbage collection
        gc.collect()
        torch.cuda.empty_cache()
        
        cnt += 1

    print("Before saving the gradients")
    torch.save(save_grad, save_name)
    print(f"Gradients saved to {save_name}")
    
    # Print final memory usage
    print("\nFinal GPU Memory Usage:")
    for i in range(device_count):
        print(f"GPU {i}: {torch.cuda.memory_allocated(i) / 1024**3:.2f}GB allocated, " 
              f"{torch.cuda.memory_reserved(i) / 1024**3:.2f}GB reserved")