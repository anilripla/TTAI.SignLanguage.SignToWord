---
title: Train
description: This sections provide details on training the model.
has_children: true
nav_order: 1
---

# Train

The section provides details on training the model.

## Setup & In-RAM Preloading (training_run.py + feature_dataset.py)

Runs once at the start of ``train.training_run``.

1. **Seed & Load CSVs**: Locks random seeds (SEED = 42), loads ``train.csv`` and ``val.csv`` from the dataset, builds a deterministic ``label_to_idx`` dictionary mapping each gloss word to an integer (0 to 2730), and saves ``checkpoints/label_map.json``.

2. **Build Datasets & Preload RAM**: Creates ``train_dataset`` (is_train=True) and ``val_dataset`` (is_train=False). Both scan ``CACHE_DIR`` for available ``.npy`` files and preload them into system RAM (``_ram_cache``) so disk I/O doesn't bottleneck training.

3. **Configure Hardware & Model**: ``fit()`` selects CUDA GPU (with bfloat16/float16 mixed precision) or physical CPU threads, initializes ``SLNeuralNetwork``, sets up ``AdamW`` with a linear warmup + cosine learning rate schedule, and builds ``train_loader`` and ``val_loader``.


## Per-Epoch Training Loop (train_one_epoch)

Repeats for EPOCHS = 60 epochs.

1. **On-the-Fly Augmentation (FeatureDataset.__getitem__)**:

	- Grabs a copy of a (64, 49, 3) array from RAM and applies random speed warping, horizontal mirroring (swapping left/right hands and pose joints), 2D rotation/scaling around the nose, 6-frame temporal masking, and Gaussian jitter.

2. **Feature Engineering (compute_features)**:
	- Applies nose-centered, median-shoulder-width-scaled coordinates, then converts (64, 49, 3) landmarks into (64, 567) features: 441 body-relative position/velocity/acceleration values + 126 wrist-centered left/right hand-shape coordinates.

	- DataLoader stacks 64 samples into a batch x of shape (64, 64, 567) and targets y of shape (64,).

3. **Forward Pass (SLNeuralNetwork.forward)**:
	
    - Masks out zero-padded frames, projects 567 features to 384 channels, passes them through ``4 dilated Conv1DBlock`` layers with ``Squeeze-and-Excitation attention``, pools across time with ``MultiHeadAttentionPooling``, and outputs raw logits of shape (64, 2731).

4. **Loss & Weight Update**:

	- nn.CrossEntropyLoss(label_smoothing=0.1) compares logits against true labels y.

	- Gradients are backpropagated, clipped (max_norm=1.0), and applied by AdamW to update the model's weights.


## Validation & Checkpointing (validate + fit)

Runs at the end of every epoch.

1. **Validation Pass**: Evaluates ``val_loader`` with ``model.eval()`` and no augmentations (is_train=False), measuring validation loss, Top-1 accuracy, and Top-5 accuracy.

2. **Step Scheduler & Save Checkpoints**:

- Updates the learning rate via scheduler.step().

- Saves the latest state (model, optimizer, scheduler, epoch) to ``checkpoints/last_sign_model.pth``.

- If validation Top-1 accuracy beats the previous record, overwrites ``checkpoints/best_sign_model.pth``.