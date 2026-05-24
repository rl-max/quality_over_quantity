import json
import os
import argparse

def main():
    # Set up argument parser
    parser = argparse.ArgumentParser(description='Create config files with different seeds.')
    parser.add_argument('--exp_name', type=str, required=True, help='Base experiment name')
    parser.add_argument('--root_config', type=str, required=True, help='Path to the root config file')
    parser.add_argument('--seeds', type=int, nargs='+', default=[1, 41, 42, 43, 44], help='List of seed IDs')
    parser.add_argument('--device', type=str, default=None, help='CUDA device to use (e.g. "cuda:0")')
    
    args = parser.parse_args()
    
    # Get arguments
    EXP_NAME = args.exp_name
    ROOT_CONFIG = args.root_config
    seed_ids = args.seeds
    
    print(f"Creating configs with experiment name: {EXP_NAME}")
    print(f"Using root config from: {ROOT_CONFIG}")
    print(f"Creating configs for seeds: {seed_ids}")
    
    # Load the original config file
    with open(ROOT_CONFIG, "r") as f:
        # Fix JSON syntax by removing trailing commas
        content = f.read()
        content = content.replace(",\n        },", "\n        },")
        content = content.replace(",\n            },", "\n            },")
        config = json.loads(content)
    
    # Create a modified config for each seed ID
    for i, seed_id in enumerate(seed_ids):
        # Update the config for this seed
        config["experiment"]["name"] = f"{EXP_NAME}_seed{seed_id}"
        config["train"]["seed"] = seed_id
        
        # Assign GPU device if specified
        if args.device is not None:
            # Either use the specified device or assign based on index
            if args.device == "auto":
                config["train"]["cuda"] = f"cuda:{i % 5}"  # Assuming 5 GPUs maximum
            else:
                config["train"]["cuda"] = args.device
        
        # Save the modified config
        output_path = f"templates/real_banana/{EXP_NAME}_seed{seed_id}.json"
        with open(output_path, "w") as f:
            json.dump(config, f, indent=4)
        
        print(f"Created config for seed {seed_id} at {output_path}")
    
    print("All config files created successfully!")

if __name__ == "__main__":
    main() 