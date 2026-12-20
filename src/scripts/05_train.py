from minipollo.train import load_configs, train
from minipollo.generate import load_model
import argparse
from pathlib import Path

parser = argparse.ArgumentParser(
    description="Reads config file path")
parser.add_argument("path", help="The config file path")
# Limit 150
args = parser.parse_args()

cfg = load_configs(Path(args.path))

train(cfg)
