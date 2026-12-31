import torch
import transformers
import accelerate
import safetensors
import numpy

print("PyTorch:", torch.__version__)
print("Transformers:", transformers.__version__)
print("Accelerate:", accelerate.__version__)
print("Safetensors:", safetensors.__version__)
print("NumPy:", numpy.__version__)
print("BF16 supported:", torch.cuda.is_bf16_supported() if torch.cuda.is_available() else "CPU reference")
print("CPU threads:", torch.get_num_threads())
