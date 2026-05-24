# Quality over Quantity (QoQ) [ICRA 2026]
Paper: https://arxiv.org/abs/2603.09056

This repository includes source code for applying QoQ curation in robomimic simulation.

## Install robomimic
- Environment installation
```bash
conda create -n qoq_robomimic python=3.9
conda activate qoq_robomimic
```
- Please refer to "https://robomimic.github.io/docs/introduction/installation.html" for any details or questions
```bash
pip3 install torch torchvision torchaudio
cd <PATH_TO_YOUR_INSTALL_DIRECTORY>
pip install -e .
```

- Install simulators (Robosuite)
```bash
cd <PATH_TO_INSTALL_DIR>
git clone https://github.com/ARISE-Initiative/robosuite.git
cd robosuite
git checkout v1.4.1
pip install -r requirements.txt
```
- Run a quick debugging (dummy) training loop to make sure robomimic is installed correctly:
- Make sure that edit robomimic/macros.py with your own wandb ID and API
```bash
cd <PATH_TO_ROBOMIMIC_INSTALL_DIR>
python examples/train_bc_rnn.py --debug
```

## Usage
- Collecting Dataset (Simulation)
```bash
python robomimic/scripts/download_datasets.py --tasks can --dataset_types paired --hdf5_types raw
python robomimic/scripts/download_datasets.py --tasks can --dataset_types ph --hdf5_types raw
```

```bash
# convert raw dataset to image dataset
bash robomimic/scripts/extract_obs_from_raw_datasets.sh
```

- Run BC-Transformer (Image-based)
```bash
bash/train.sh
```

- Calculate qoq and save qoq score
```bash
bash/calculate_qoq_simulation.sh
```

- Curate dataset from the score
```bash
python robomimic/curate_dataset/main.py
```

### Retrieval Baseline
- Train VAE to get embedding
```bash
python robomimic/scripts/train_vae.py \
--config robomimic/exps/templates/embedder_vae_image.json
```

- Calculate Retrieval score
```bash
bash/calculate_retrieval_simulation.sh
```

### TroubleShooting

- If robosuite.__version__ is missing (try reinstalling robosuite)
```bash
pip uninstall robosuite
pip install robosuite==1.4.1
```
