# save_illus.py

import os 
import random 
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--name', type=str, required=True, help='folder name for saving illustrations')
parser.add_argument('--samples_dir', type=str, default='samples')
parser.add_argument('--n_images', type=int, default=10)
args = parser.parse_args()

