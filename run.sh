#!/bin/bash
set -a 

PROTO_DIR="../CORT-contracts"
PROTO_FILE="$PROTO_DIR/video_processing.proto"

python -m grpc_tools.protoc \
  -I"$PROTO_DIR" \
  --python_out=. \
  --grpc_python_out=. \
  "$PROTO_FILE"

python main.py
