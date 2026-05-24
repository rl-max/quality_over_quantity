import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm


def rapid_tracin(
    rapid_grad_train, rapid_grad_val, indices, chunk_size=512, device="cuda"
):
    print("TracIn")
    n_train = len(rapid_grad_train)

    # Calculate avg gradient of validation set
    val_grad = torch.zeros_like(rapid_grad_val[0])
    for i, grad in enumerate(rapid_grad_val):
        if i in indices:
            val_grad += grad
    val_grad /= len(indices)

    # Move validation gradient to GPU
    val_grad_gpu = val_grad.to(device)
    # Initialize the result tensor
    rapidinf = torch.zeros(n_train)

    # Perform chunked dot product calculation
    print("Calculating dot products in chunks to avoid memory overflow")
    for i in tqdm(range(0, n_train, chunk_size)):
        end_i = min(i + chunk_size, n_train)
        train_grads_chunk = torch.stack(rapid_grad_train[i:end_i]).to(device)  # Move chunk to GPU
        val_grad_dots_chunk = torch.matmul(train_grads_chunk, val_grad_gpu.t())
        rapidinf[i:end_i] = -1 * val_grad_dots_chunk.cpu()  # Move result back to CPU
        torch.cuda.empty_cache()

    print("Completed chunked computation of rapidinf")
    return rapidinf


def parse_tuple(arg):
    return tuple(map(int, arg.split(",")))


# -------------------- New Normalization Features --------------------
def embed_state_action(train_actions: np.ndarray, train_states: np.ndarray, val_actions: np.ndarray, val_states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    train_embedding = np.concatenate((train_actions, train_states), axis = 1)
    val_embedding = np.concatenate((val_actions, val_states), axis = 1)
    return train_embedding, val_embedding


def calculate_bounds_optimized(train_embedding, val_embedding, batch_size=1000):
    """
    Optimized version of calculate_bounds using batch processing.
    """
    similarity_matrix = pairwise_cosine_similarity_batch(train_embedding, val_embedding, batch_size)
    # -pairwise_l2_distance_batch(train_embedding, val_embedding, batch_size)
    
    F_plus = np.max(similarity_matrix)
    F_minus = np.min(np.max(similarity_matrix, axis=1))
    print(f"F_plus: {F_plus}. F_minus: {F_minus}")
    return F_plus, F_minus, similarity_matrix


def retrieve_transitions(train_embedding, val_embedding):
    """
    Retrieve transitions based on the retrieval condition.
    """
    # Step 1: Calculate F+ and F-
    F_plus, F_minus, similarity_matrix = calculate_bounds_optimized(train_embedding, 
                                                                    val_embedding,
                                                                    batch_size=10)
    
   
    max_similarity_per_train = np.max(similarity_matrix, axis=1)
    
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
        batch_a = embedding_a[i:i + batch_size]  # Shape: (batch_size, D)
        
        # Compute pairwise L2 distances for this batch
        batch_distances = np.linalg.norm(batch_a[:, None, :] - embedding_b[None, :, :], axis=-1)
        
        # Store the result in the appropriate slice
        distances[i:i + batch_size] = batch_distances
    print("Batch computing the distance complete")
    return distances


def pairwise_cosine_similarity_batch(embedding_a, embedding_b, batch_size=1000):
    """
    Compute pairwise cosine similarity in batches to reduce memory usage.
    
    Args:
        embedding_a: ndarray of shape (N, D)
        embedding_b: ndarray of shape (M, D)
        batch_size: Size of batches for embedding_a
        
    Returns:
        similarities: ndarray of shape (N, M) containing pairwise cosine similarities
    """
    N, D = embedding_a.shape
    M = embedding_b.shape[0]
    similarities = np.zeros((N, M), dtype=np.float32)  # Result storage
    print("Batch computing cosine similarity between embeddings")
    
    # Normalize embeddings (L2 normalization)
    embedding_a_norm = embedding_a 
    # / np.linalg.norm(embedding_a, axis=1, keepdims=True)
    embedding_b_norm = embedding_b 
    # / np.linalg.norm(embedding_b, axis=1, keepdims=True)

    for i in tqdm(range(0, N, batch_size)):
        # Process a batch of size `batch_size` from embedding_a
        batch_a = embedding_a_norm[i:i + batch_size]  # Shape: (batch_size, D)
        
        # Compute pairwise cosine similarity using dot product
        batch_similarities = np.dot(batch_a, embedding_b_norm.T)  # (batch_size, M)
        
        # Store the result in the appropriate slice
        similarities[i:i + batch_size] = batch_similarities

    print("Batch computing cosine similarity complete")
    return similarities


def qoq(rapid_grad_train,
        rapid_grad_val,
        ):

    rapid_grad_train = np.array(rapid_grad_train)
    rapid_grad_val = np.array(rapid_grad_val)
    # train_norms = np.linalg.norm(rapid_grad_train, axis=1, keepdims=True)
    # rapid_grad_train = rapid_grad_train / train_norms

    # val_norms = np.linalg.norm(rapid_grad_val, axis=1, keepdims=True)
    # rapid_grad_val = rapid_grad_val / val_norms
    
    print(rapid_grad_train.shape)
    print(rapid_grad_val.shape)
    influence_score = -retrieve_transitions(rapid_grad_train, rapid_grad_val)
    
    return influence_score