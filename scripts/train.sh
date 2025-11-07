#!/bin/bash
name="test_train_datalab"
outdir="outputs"
n_gpu=1
export DATA="/projects/m25146/data/"

echo "Launching test for $name"

sbatch <<EOT
#!/bin/bash
#SBATCH -p mesonet 
#SBATCH -N 1
#SBATCH -c 28
#SBATCH --gres=gpu:${n_gpu}
#SBATCH --time=02:30:00
#SBATCH --mem=256G
#SBATCH --account=m25146        # Your project account 
#SBATCH --job-name=gan_train    # Job name
#SBATCH --output=${outdir}/%x_%j.out
#SBATCH --error=${outdir}/%x_%j.err

source venv/bin/activate

python train.py \
  --epochs 500 \
  --g_lr 0.0001 \
  --d_lr 0.0002 \
  --batch_size 128 \
  --gpus 1 \
  --ada \
  --diffaug "translation" \
  --pr_lambda 0.7 \
  --r1_gamma 2.0 \
  --lr_decay 0.999 \
  --ada_target 0.55


EOT