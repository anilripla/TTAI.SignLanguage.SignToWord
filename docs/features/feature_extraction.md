---
title: Feature Extraction
description: Key features are extracted from a short movie file so the model can make predictions.
has_children: true
nav_order: 7
---

# Dataset

ASL Citizen is a large-scale, video dataset for Isolated Sign Language Recognition (ISLR) created by Microsoft Research, Boston University, the University of Washington, and the University of Maryland. Released in 2023, it is the largest public single-sign American Sign Language (ASL) dataset to date, containing roughly 84,000 videos across 2,731 distinct ASL signs (glosses) recorded by 52 Deaf and hard-of-hearing signers.

# Video Description

The dataset comprises short video files (2 -3 seconds) in length of various persons signing a word. The data set is organized across 2,731 distinct words (glosses).

# Body and Hand Landmarks

Using body and hand landmarks instead of raw videos strips out visual noise, shrinks data size by over 99%, and lets models train and run in real time on everyday devices.

Raw video frames contain millions of pixels describing lighting, wallpaper, clothing, and skin tone—none of which change the meaning of a sign. Extracting landmarks keeps only the geometric motion of the signer.

## MediaPipe

MediaPipe is an open-source, cross-platform framework developed by Google for building multimodal (such as video, audio, and sensor data) machine learning pipelines.

It is widely used for real-time computer vision tasks—such as tracking human poses, hands, and faces—without requiring heavy server-side hardware or deep machine learning expertise to set up.

## 1. MediaPipe Pose Landmarks

The full MediaPipe Pose Landmarker detects 33 3D body keypoints spanning the face, torso, arms, and legs.

Upper-Body Subset (POSE_UPPER): For sign language and upper-body gesture models, lower-body joints (hips, knees, ankles, feet) add noise rather than signal. The pipeline slice **7** core upper-body indices:
-  Face anchor: 0 (Nose)
-  Shoulders: 11 (Left Shoulder), 12 (Right Shoulder)
- Elbows: 13 (Left Elbow), 14 (Right Elbow)
- Wrists: 15 (Left Wrist), 16 (Right Wrist)

![Media Pipe Body Pose](../images/body_pose.png)


## 2. MediaPipe Hand Landmarks (21 Keypoints per Hand)

The MediaPipe Hand Landmarker detects 21 3D keypoints per hand alongside a handedness classification (Left or Right).

- 0: Wrist (root anchor of the hand skeleton)
- 1 – 4: Thumb (CMC, MCP, IP, TIP)
- 5 – 8: Index finger (MCP, PIP, DIP, TIP)
- 9 – 12: Middle finger (MCP, PIP, DIP, TIP)
- 13 – 16: Ring finger (MCP, PIP, DIP, TIP)
- 17 – 20: Pinky finger (MCP, PIP, DIP, TIP)

![Media Pipe Body Pose](../images/hand_landmarks.png)

## Positions

Normalized position transforms raw camera-frame landmark coordinates (x, y, z) into a body-relative coordinate system so a sign looks identical regardless of where the signer stands or how close they are to the camera.

Using the nose (index 0) as the translation origin anchors every landmark directly to the signer's head—the primary spatial reference point in sign language.

Shoulder scaling divides centered landmark coordinates by the distance between the left and right shoulders (index 1 and index 2) so every signer's body proportions and camera distance normalize to a consistent unit scale.

## Velocity and Acceleration

In sign language recognition, velocity and acceleration are temporal motion features computed from the frame-to-frame changes in landmark coordinates (x, y, z). While raw landmark positions tell the model what handshape is being formed at a single instant, velocity and acceleration capture how fast and in what direction the hands are moving—which is essential for distinguishing signs that share the same handshape.

## Temporal Features

Video frames are individual spatial snapshots of a sign, sequence length (SEQ_LEN) standardizes variable-length videos into a fixed number of time steps, and temporal features capture how landmarks evolve across those time steps.

Because sign language is a 4D visual language (3D space + time), a single frame only captures a static pose. Combining consistent frame sampling (SEQ_LEN) with temporal features lets the neural network recognize movement patterns regardless of whether a signer signs fast or slow.

# extractor.py

``extractor.py`` converts raw sign language videos into compact, fixed-length ``.npy`` skeleton files containing 49 3D pose and hand keypoints per frame so the AI model can train quickly without decoding video files.


## What It Does Step-by-Step

- Finds Videos to Process: Scans SPLITS_DIR CSVs and VIDEO_DIR for videos, then skips any that already have a cached .npy file in CACHE_DIR (while cleaning up any broken .tmp.npy files from interrupted runs).

- Distributes Work Across CPUs & Nodes: Splits the video list across multiple machines if using sharding (--shard-idx, --num-shards) and runs parallel worker processes across CPU cores (ProcessPoolExecutor), loading the MediaPipe models once per worker for maximum speed.

- Extracts 49 Landmarks per Frame: For each sampled frame in a video:
    - Downscales wide frames to MAX_FRAME_WIDTH (640px) to match mobile camera resolution.
	- Runs MediaPipe's Pose and Hand trackers in VIDEO mode.
	- Pulls 7 upper-body points (nose, shoulders, elbows, wrists) + 21 left-hand points + 21 right-hand points (49 total (x, y, z) coordinates).

- Standardizes Sequence Length: Linearly resamples the variable-length video frames into a fixed (SEQ_LEN, 49, 3) tensor so every video has the exact same number of time steps.

- Saves Crash-Safe .npy Files: Writes each processed tensor to a hidden temporary file first and atomically renames it to <video_name>.npy so pressing Ctrl+C never leaves corrupted cache files.

# visualizer.py

``visualizer.py`` (SampleVisualizer) generates a horizontal contact-sheet image from a video by sampling evenly spaced frames, drawing color-coded landmark dots onto the person, and printing each landmark's position, velocity, and acceleration values in the top-left corner.

It acts as a visual debugging tool to inspect both raw landmark alignment on the video and the computed motion features from the dataset.

![Media Pipe Body Pose](../images/visualizer.jpg)



