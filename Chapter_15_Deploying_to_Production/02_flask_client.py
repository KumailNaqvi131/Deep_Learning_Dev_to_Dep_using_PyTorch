"""
Chapter 15 — Deploying to production
Topic 2: Calling the server (book section 15.1.1)

Sends one nodule crop and one non-nodule crop to the server from 01_flask_server.py.
Uses only the standard library (urllib), so it shows what a multipart request is.
The book does the same with curl:

    curl -X POST -F "meta=@meta.json" -F "blob=@blob.bin" http://127.0.0.1:8000/predict

Run (with the server running in another terminal):
    python 02_flask_client.py
"""

import argparse
import json
import sys
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from common.luna_dsets import LunaDataset

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://127.0.0.1:8000/predict")
args = parser.parse_args()


def post_multipart(url, files):
    """files: {field_name: bytes}. Returns the decoded JSON response."""
    boundary = uuid.uuid4().hex
    body = b""
    for name, content in files.items():
        body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; "
                 f"filename=\"{name}\"\r\nContent-Type: application/octet-stream\r\n\r\n").encode()
        body += content + b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(url, data=body, method="POST",
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=30) as response:
        return json.loads(response.read())


ds = LunaDataset(val_stride=10, isValSet_bool=True, sortby_str="label_and_size")
for ndx in (0, len(ds) - 1):
    crop, label_t = ds[ndx][0], ds[ndx][1]
    files = {"meta": json.dumps({"shape": list(crop.shape)}).encode(),
             "blob": crop.numpy().astype(np.float32).tobytes()}
    try:
        print(f"is nodule: {bool(label_t[1])!s:5s} -> {post_multipart(args.url, files)}")
    except OSError as e:
        sys.exit(f"Could not reach {args.url} ({e}). Start the server first: python 01_flask_server.py")
