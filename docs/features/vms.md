---
title: Feature Extraction - Virtual Machines
description: Run extraction on Virtual Machines
parent: Feature Engineering
nav_order: 2
---

# Feature Extraction Using Multiple Linux VMs

This section covers feature extraction using multiple Linux Virtual Machines.

![Media Pipe Body Pose](../images/extractor_vms.png)

Execute ``run_extractor.py`` across multiple VMs to generate the ``.npy`` files to train the model.

**Follow these instructions for each VM**

# Install the project

- SSH into your VM and ensure git and Python 3.10+ are available:

```bash
ssh user@vm-ip
python3 --version   # Should be 3.12.x
```

- Install required packages on Ubuntu/Debian:

```bash
sudo apt update && sudo apt install -y git python3-venv python3-pip unzip libegl1 libgles2 libgl1
```

- Clone the repository project into a workspace folder (for example, ~/projects):

```bash
mkdir -p ~/projects && cd ~/projects
git clone --filter=blob:none --no-checkout https://github.com/anilripla/TTAI.SignLanguage.SignToWord.git
cd TTAI.SignLanguage.SignToWord
git sparse-checkout init --cone
git sparse-checkout set src/TTAI.SignLanguage.SignToWord/TTAI.SignLanguage.SignToWord.Model
git checkout main
```

- Isolate project packages in a virtual environment so system Python stays clean:

```bash
cd ~/projects/TTAI.SignLanguage.SignToWord
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r src/TTAI.SignLanguage.SignToWord/TTAI.SignLanguage.SignToWord.Model/requirements.txt
```
# Download and Save the ASL Citizen DataSet (~42.8 GB)

- Use wget -c (resumable download) directory ``/var/tmp/asl_data``:

```bash
mkdir -p /var/tmp/asl_data
cd /var/tmp/asl_data

wget -c "https://download.microsoft.com/download/b/8/8/b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip" -O ASL_Citizen.zip
```

- You can also download to a shared drive and do a one time save to the VM

- Extract & Arrange videos/, splits/, and processed_cache/

```bash
cd /var/tmp/asl_data
unzip -q ASL_Citizen.zip
mkdir -p /var/tmp/asl_data/processed_cache
```

# Example Keypoint Extraction on 3 VMs

With `--num-shards 3`, all discovered videos are sorted deterministically into a single ordered list `all_videos` and assigned by index (`i % 3`):

* **VM 1 (`--shard 0`):** Processes indices `0, 3, 6, 9, ...`
* **VM 2 (`--shard 1`):** Processes indices `1, 4, 7, 10, ...`
* **VM 3 (`--shard 2`):** Processes indices `2, 5, 8, 11, ...`

- Execute ``run_extractory.py`` , for Shard 0 (VM 1)

```bash
~/projects/TTAI.SignLanguage.SignToWord/.venv/bin/python -c "import cv2, mediapipe as mp; print('cv2:', cv2.__version__, '| mp:', mp.__version__)"

cd ~/projects/TTAI.SignLanguage.SignToWord/src/TTAI.SignLanguage.SignToWord/TTAI.SignLanguage.SignToWord.Model

export ASL_ENV=vm
export ASL_DATA_DIR=/var/tmp/asl_data

~/projects/TTAI.SignLanguage.SignToWord/.venv/bin/python -u -m extractor.run_extractor \
  --video-dir /var/tmp/asl_data/ASL_Citizen/videos \
  --splits-dir /var/tmp/asl_data/ASL_Citizen/splits \
  --shard 0 \
  --num-shards 3 \
  2>&1 | tee /var/tmp/asl_data/shard_0.log
```

- files will be saved at location ``/var/tmp/asl_data/processed_cache``

- **Do not close the SSH window** while the progress bar is active, or Linux will terminate the process. (If you ever restart it, your script automatically skips everything already saved in /var/tmp/asl_data/processed_cache and resumes right where it left off)

- If you want to check live disk output, **use a second SSH terminal** if you want to watch the ``.npy`` files populate:

- For Shard 1 (VM 2) and Shard 2 (VM 3), use the exact same command with --shard 1 / shard_1.log and --shard 2 / shard_2.log.

## Combining Output `.npy` Files Across Shards

When you run `extractor.py` across 3 VMs using `--shard 0`, `--shard 1`, and `--shard 2` with `--num-shards 3`, each VM processes a disjoint slice of videos and writes individual `<video_stem>.npy` files of shape `(SEQ_LEN, 49, 3)` (`float32`) to `CACHE_DIR` (`processed_cache/`).

### Combining Output `.npy` Files From Local VM Storage

Because each VM writes its shard's output (`--shard 0`, `--shard 1`, or `--shard 2` with `--num-shards 3`) to its own **local disk** (`CACHE_DIR`, e.g., `/var/tmp/asl_data/processed_cache`), consolidate all finalized `<video_stem>.npy` files into a single directory before running validation or model training.

- Pull completed `.npy` files to a Shared Storage location

- For instance, you can use ``rsync`` to save the files to a shared location

```bash
rsync -avP /var/tmp/asl_data/processed_cache/ admin_user@192.168.1.X:/volume1/ASLSharedFolder/processed_cache/
```

  - Verify all ```.npy`` files are combined in the single directory and use these files to train the model.



 


