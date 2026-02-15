#!/bin/bash
set -a 

PROTO_DIR="/c/Users/Ronit Ahuja/Startup/CORT/CORT-contracts"
PROTO_FILE="$PROTO_DIR/video_processing.proto"

python -m grpc_tools.protoc \
  -I"$PROTO_DIR" \
  --python_out=. \
  --grpc_python_out=. \
  "$PROTO_FILE"

# watchmedo auto-restart \
#   --patterns="*.py;*.proto" \
#   --recursive \
#   -- bash -c '
#     python -m grpc_tools.protoc \
#       -I"/c/Users/Ronit Ahuja/Startup/CORT/CORT-contracts" \
#       --python_out=. \
#       --grpc_python_out=. \
#       "/c/Users/Ronit Ahuja/Startup/CORT/CORT-contracts/video_processing.proto"

#     ./venv/Scripts/python.exe main.py
#   '

python main.py
