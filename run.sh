docker run --runtime=nvidia --gpus all -it --rm \
  --shm-size=16g \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -v "$(pwd)":/workspace \
  -w /workspace \
  nvcr.io/nvidia/pytorch:25.03-py3 \
  python main.py
