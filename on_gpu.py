import os
import subprocess
import time

os.chdir("/content/CORT-video")

# 1. Install dependencies
os.system("apt-get install -y libcublas-12-0 2>/dev/null")
os.system("uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
os.system("sed -i '/pywin32/d;/onnx-simplifier/d;/onnxruntime/d' requirements.txt")
os.system("uv pip install 'grpcio>=1.76.0,<1.78.0' 'grpcio-tools>=1.76.0,<1.78.0' --no-build-isolation")
os.system("uv pip install -r requirements.txt --no-build-isolation")
os.system("uv pip install onnxruntime-gpu onnx-simplifier --no-build-isolation")

# 2. Create .env file
env_content = """
MODEL_DETECTOR_PATH=https://drive.google.com/file/d/13_pg8O3jOVyM1FEh02syduKQVh8B0Wvy/view?usp=drive_link
MODEL_RECOGNIZER_PATH=https://drive.google.com/file/d/1RP93gcvEtaRokG2NJFiVWLyxe6-2NaR4/view?usp=drive_link

AWS_ACCESS_KEY_ID=AKIAYH6WCV2VHG6SVWFX
AWS_SECRET_ACCESS_KEY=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
AWS_REGION=ap-south-1

PORT=50051

MONGO_URI=mongodb+srv://ahujaronit:ronitahuja192003@cluster0.nwl3iev.mongodb.net/?appName=Cluster0
MONGO_DB=CORT

QDRANT_URL=https://3e81a1b3-ed64-43b4-91dc-1ca66d574113.us-west-2-0.aws.cloud.qdrant.io:6333
QDRANT_API_KEY=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.a5vph2-os2VrMenGspp3xjZ3kguMcScU3Y_eCGTMt4I

VECTOR_SIZE=512
"""

with open("/content/CORT-video/.env", "w") as f:
    f.write(env_content.strip())

# 3. Check GPU
import torch
print("CUDA available:", torch.cuda.is_available())


# 4. Install and connect tailscale
subprocess.run("curl -fsSL https://tailscale.com/install.sh | sh", shell=True, check=True)

subprocess.Popen(
    ["/usr/sbin/tailscaled", "--tun=userspace-networking", "--state=mem:"],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
)
time.sleep(5) 

result = subprocess.run(
    ["tailscale", "up",
     "--authkey=tskey-auth-kPpiNZKa8V11CNTRL-vXBENgg1FJCcDmvnZCwqHCqxA2F6115i4",
     "--hostname=colab-gpu",
     "--accept-dns=false"],
    capture_output=True, text=True, timeout=30
)

time.sleep(5)

ip_result = subprocess.run(["tailscale", "ip"], capture_output=True, text=True)
print("Tailscale IP:", ip_result.stdout)

if not ip_result.stdout.strip():
    print("ERROR: Tailscale did not connect! Check auth key.")
else:
    print("✅ Colab connected to Tailscale! Now starting server...")
    # Start server
    server = subprocess.Popen(["bash", "run.sh"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in server.stdout:
        print(line.decode(), end="")