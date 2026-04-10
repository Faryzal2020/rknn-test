FROM --platform=linux/amd64 ubuntu:22.04

# Avoid prompts during installation
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    python3.10-dev \
    gcc \
    g++ \
    libglib2.0-0 \
    libgl1-mesa-glx \
    libsm6 \
    libxext6 \
    libxrender-dev \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Set python3.10 as default python
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1

# Upgrade pip
RUN python -m pip install --upgrade pip

# Create workspace
WORKDIR /workspace

# Copy the RKNN toolkit wheel and requirements
# We assume the user runs docker build from the root of the project
# and has the rknn-toolkit2 directory available.
COPY rknn-toolkit2-2.3.2/rknn-toolkit2/packages/x86_64/rknn_toolkit2-2.3.2-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl /tmp/
COPY rknn-toolkit2-2.3.2/rknn-toolkit2/packages/x86_64/requirements_cp310-2.3.2.txt /tmp/

# Install dependencies and then the RKNN toolkit
RUN pip install -r /tmp/requirements_cp310-2.3.2.txt
RUN pip install /tmp/rknn_toolkit2-2.3.2-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
# We pin onnx==1.16.1 *after* the toolkit to prevent it from being upgraded to 1.19.0+
# which removed 'onnx.mapping'. 1.16.1 satisfies the toolkit's requirement >=1.16.1.
RUN pip install onnx==1.16.1

# Default command
CMD ["bash"]
