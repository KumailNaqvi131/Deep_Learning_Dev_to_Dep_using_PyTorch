"""
Chapter 15 — Deploying to production
Topic 1: Our model behind a Flask server (book section 15.1.1)

A web service that accepts a CT crop and answers with the nodule probability:

    POST /predict   multipart form with two files:
        meta : JSON like {"shape": [1, 32, 48, 48]}
        blob : the raw float32 bytes of the crop
    -> {"prob_malignant": 0.93}     (the book's key name; here it is the nodule probability)

Run:
    python 01_flask_server.py                 # serves on http://127.0.0.1:8000 (Ctrl+C to stop)
    python 02_flask_client.py                 # in a second terminal: send a request
    python 01_flask_server.py --selftest      # no server: call the endpoint in-process and exit

Needs:  pip install flask
"""

import argparse
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from common.luna_models import LunaModel
from common.luna_pretrained import cls_model_path

try:
    from flask import Flask, jsonify, request
except ImportError:
    print("This script needs Flask: pip install flask  (skipping)")
    sys.exit(0)

parser = argparse.ArgumentParser()
parser.add_argument("--model", default=None, help="a .state file (default: the Chapter 12 classifier)")
parser.add_argument("--port", type=int, default=8000)
parser.add_argument("--selftest", action="store_true")
args = parser.parse_args()

# Load the model once, at startup
model = LunaModel()
state = torch.load(args.model or cls_model_path(), map_location="cpu", weights_only=False)
model.load_state_dict(state["model_state"])
model.eval()


def run_inference(in_tensor):
    with torch.no_grad():
        # LunaModel expects a batch: add a dimension, then remove it again
        out_tensor = model(in_tensor.unsqueeze(0))[1].squeeze(0)
    probs = out_tensor.tolist()
    return {"prob_malignant": probs[1]}


app = Flask(__name__)


@app.route("/predict", methods=["POST"])
def predict():
    meta = json.load(request.files["meta"])
    blob = request.files["blob"].read()
    in_tensor = torch.from_numpy(np.frombuffer(blob, dtype=np.float32).copy())
    in_tensor = in_tensor.view(*meta["shape"])
    out = run_inference(in_tensor)
    return jsonify(out)


if __name__ == "__main__":
    if args.selftest:
        from common.luna_dsets import LunaDataset
        ds = LunaDataset(val_stride=10, isValSet_bool=True, sortby_str="label_and_size")
        client = app.test_client()
        for ndx in (0, len(ds) - 1):                      # a nodule and a non-nodule
            crop, label_t = ds[ndx][0], ds[ndx][1]
            data = {"meta": (io.BytesIO(json.dumps({"shape": list(crop.shape)}).encode()), "meta.json"),
                    "blob": (io.BytesIO(crop.numpy().astype(np.float32).tobytes()), "blob.bin")}
            response = client.post("/predict", data=data, content_type="multipart/form-data")
            print(f"is nodule: {bool(label_t[1])!s:5s} -> server says {response.get_json()}")
    else:
        app.run(host="127.0.0.1", port=args.port)
