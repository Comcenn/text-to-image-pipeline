import torch, torchvision


if __name__ == "__main__":
    print("Torch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("Torchvision:", torchvision.__version__)
    print("CUDA available:", torch.cuda.is_available())