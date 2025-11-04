# save_illus.py

import os 
import random 
import argparse
import shutil
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--name', type=str, required=True, help='folder name for saving illustrations')
parser.add_argument('--dir', type=str, default='samples')
parser.add_argument('--n_img', type=int, default=10)
args = parser.parse_args()

def save_random_images(samples_dir, output_name, n_images=10):
    samples_path = Path(samples_dir)
    image_files = list(samples_path.glob('*.png')) + list(samples_path.glob('*.jpg'))
    
    selected = random.sample(image_files, min(n_images, len(image_files)))
    
    output_dir = Path(output_name)
    output_dir.mkdir(exist_ok=True)
    
    for img in selected:
        shutil.copy2(img, output_dir / img.name)
    
    print(f"Copied {len(selected)} images to {output_name}/")

if __name__ == '__main__':
    save_random_images(args.dir, args.name, args.n_img)