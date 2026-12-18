---
title: Feature Engineering
description: Key features are extracted from a short movie file so the model can make predictions.
has_children: true
nav_order: 1
---

# Feature Engineering

This section covers how to extract features from the dataset and perform feature engineering to train the model.

# Body and Hand Landmarks

Using body and hand landmarks instead of raw videos strips out visual noise, shrinks data size by over 99%, and lets models train and run in real time on everyday devices.

Raw video frames contain millions of pixels describing lighting, wallpaper, clothing, and skin tone—none of which change the meaning of a sign. Extracting landmarks keeps only the geometric motion of the signer.

## MediaPipe

MediaPipe is an open-source, cross-platform framework developed by Google for building multimodal (such as video, audio, and sensor data) machine learning pipelines.

It is widely used for real-time computer vision tasks—such as tracking human poses, hands, and faces—without requiring heavy server-side hardware or deep machine learning expertise to set up.

## MediaPipe Pose Landmarks

The full MediaPipe Pose Landmarker detects 33 body landmarks spanning the face, torso, arms, and legs.

### Upper-Body Subset (POSE_UPPER)

For sign language and upper-body gesture models, lower-body joints (hips, knees, ankles, feet) add noise rather than signal. The pipeline slice **7** core upper-body indices:

- Face anchor: 0 (Nose)
- Shoulders: 11 (Left Shoulder), 12 (Right Shoulder)
- Elbows: 13 (Left Elbow), 14 (Right Elbow)
- Wrists: 15 (Left Wrist), 16 (Right Wrist)

![Media Pipe Body Pose](../images/body_pose.png)

## MediaPipe Hand Landmarks (21 Landmarks per Hand)

The MediaPipe Hand Landmarker detects 21 landmarks per hand alongside a handedness classification (Left or Right).

- 0: Wrist (root anchor of the hand skeleton)
- 1 – 4: Thumb (CMC, MCP, IP, TIP)
- 5 – 8: Index finger (MCP, PIP, DIP, TIP)
- 9 – 12: Middle finger (MCP, PIP, DIP, TIP)
- 13 – 16: Ring finger (MCP, PIP, DIP, TIP)
- 17 – 20: Pinky finger (MCP, PIP, DIP, TIP)

![Media Pipe Body Pose](../images/hand_landmarks.png)

## Body-Relative Positions

Feature engineering centers valid landmarks on the nose (index 0) in each frame. If the nose is missing, it uses that frame's shoulder midpoint when both shoulders are available; frames without either anchor use the median valid anchor for that clip. This reduces sensitivity to where the signer appears in the image while retaining each hand's position relative to the body.

Coordinates are divided by the clip's median 3D distance between the left and right shoulders (indices 1 and 2), reducing scale variation from camera distance and signer size. If no valid shoulder pairs are available, the scale defaults to 1.0; if no nose or shoulder anchor is available, the original coordinates are retained. Missing landmarks remain zero. Training and release inference apply this transformation inside feature computation, after training augmentation and before velocity/acceleration features are calculated.

# landmark_extractor.py

``landmark_extractor.py`` converts raw sign language videos into compact, fixed-length ``.npy`` skeleton files containing 49 pose and hand landmarks per frame so the AI model can train quickly without decoding video files.


## What It Does Step-by-Step

- Finds Videos to Process: Scans SPLITS_DIR CSVs and VIDEO_DIR for videos, then skips any that already have a cached ``.npy`` file in CACHE_DIR (while cleaning up any broken .tmp.npy files from interrupted runs).

- Distributes Work Across CPUs & Nodes: Splits the video list across multiple machines if using sharding (--shard-idx, --num-shards) and runs parallel worker processes across CPU cores (``ProcessPoolExecutor``), loading the MediaPipe models once per worker for maximum speed.

- Extracts 49 Landmarks per Frame: For each sampled frame in a video:
    - Downscales wide frames to MAX_FRAME_WIDTH (640px) to match mobile camera resolution.
	- Runs MediaPipe's Pose and Hand trackers in VIDEO mode.
	- Pulls 7 upper-body points (nose, shoulders, elbows, wrists) + 21 left-hand points + 21 right-hand points (49 total (x, y, z) coordinates).

- Standardizes Sequence Length: Linearly resamples the variable-length video frames into a fixed (SEQ_LEN, 49, 3) tensor so every video has the exact same number of time steps.

- Saves Crash-Safe .npy Files: Writes each processed tensor to a hidden temporary file first and atomically renames it to <video_name>.npy so pressing Ctrl+C never leaves corrupted cache files.

# landmark_visualizer.py

``landmark_visualizer.py`` validates extracted 49-landmark sequences for handedness accuracy and renders an annotated verification video overlaying the pose and hand skeletons onto the original video frames.

![Media Pipe Body Pose](../images/landmarks_visualizer.png)

This serves mainly as a test and debugging tool to visualize landmarks created on a video file.


# run_landmark_extractor.py

``run_landmark_extractor.py`` is the command-line entrypoint script that configures the runtime environment and launches LandmarkExtractor (from ``.landmark_extractor.py``) to batch-extract and cache video landmarks.

# Extracting landmarks from the training dataset

You should follow the instructions in the following links to extract landmarks from the video dataset and store them as ``.npy`` files for training the model.

- [Extracting Landmarks using Multiple Linux VMs](vms.md)
- [Extracting Landmarks using a Windows PC]()

# Feature Engineering

Once the pose and hand landmarks are identified in (64, 49, 3) tensors (64 video frames x 49 hand and pose land marks x 3 spatial coordinates (x,y,z)) , each tensor is saved as a ``.npy`` file. 

## ``feature_dataset.py``

``feature_dataset.py`` loads the pre-extracted landmark ``.npy`` sequences, optionally augments them during training, and engineers the (64, 567) kinematic feature tensors consumed by ``SLNeuralNetwork``.

### Bulk File Matching

Scans ``.npy`` files and matches each ``video`` with an index representing a ``word``.

### RAM Caching (Optional)

Loads unique ``.npy`` files in RAM so epochs don't hit the disk repeatedly.

### Augmentation

During training, landmark features as augmented to prevent over-fitting (memorization) of the features. The following augmentations are applied:

- Temporal speed warping - signers perform the same word at different speeds

- Hand & upper-body mirroring - Flipping the X axis and swapping left/right pose joints and hand arrays simulates left- vs. right-handed signers

- 2D affine rotation - Accounts for tilted cameras, leaning posture, varying distance from the camera, and differences in signer body proportions.

- Temporal masking - Simulates brief tracking dropouts, motion blur

- Gaussian jitter - Mimics small MediaPipe landmark detection noise during live inference

### Tensor Transformation

The ``compute_features`` function centers and scales raw (T, 49, 3) landmarks relative to the body, then transforms them into the (64, 567) feature matrix expected by ``SLNeuralNetwork``. It computes velocity (vel) and acceleration (acc) from the normalized positions, concatenating position, velocity, and acceleration into 441 features per frame.

#### Position, Velocity and Acceleration

At a high level, velocity and acceleration describe how the body and hands are moving over time, rather than just where they are in a single frame:

- Position (kp): Where the hands and joints are at each frame.

- Velocity (vel): How fast and in which direction each joint is moving from one frame to the next (e.g., moving up vs. down, fast swipe vs. slow drift).

- Acceleration (acc): How the movement itself is changing (e.g., starting a motion, stopping abruptly, bouncing, or reversing direction).

In sign language, a static snapshot isn't enough—two different signs can use the exact same handshape in the same spot and differ only by movement (such as a single outward motion vs. a quick back-and-forth tap). Providing velocity and acceleration alongside raw positions lets the model directly see motion direction, speed, and turning points at every frame

#### Compute wrist-centered hand shapes

Subtract each hand's wrist coordinates from its 21 landmarks (keeping undetected hands at 0.0) and flatten into shape.

## ``__getitem__``

``__getitem__`` concatenate and convert to PyTorch tensor. It joins global (64, 441) and local hand (64, 126) arrays into (64, 567) tensors and returns them tensor along with the tensor label (word).

## Testing

### ``feature_visualizer.test.py`` 

``feature_visualizer.test.py`` provides a visual image to test and the debug the ``compute_features``. It will read a video from the dataset, sample 5 frames and show the landmarks on each frame visually. It will also list out the ``position``, ``velocity`` and ``acceleration`` of each landmark.

![Media Pipe Body Pose](../images/feature_visualizer.jpg)

### ``feature_dataset_test.py``

``feature_dataset_test`` will read a ``.npy`` fie from the cache and generate the feature tensor(64,567) and the label index use for training. The test also maps the label index to the word (gloss).
``FeatureDataset.__getitem__`` outputs the raw input features (x) and the ground-truth target (y), while ``SLNeuralNetwork`` produces the logits. ``SLNeuralNetwork.forward(x)`` takes the input features (x) of shape (B, 64, 567) and outputs raw logits of shape (B, 2731), B = batch. ``nn.CrossEntropyLoss`` compares ``SLNeuralNetwork`` logits against the true answer (y) (the integer class index from ``FeatureDataset``).

![Media Pipe Body Pose](../images/feature_dataset.png)