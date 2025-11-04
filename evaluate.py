import torch 
import torchvision 
import numpy as np 
from scipy import linalg
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm
from PIL import Image 
import os 
import argparse

# Calculate FID
def FID(real_feat, gen_feat):
    # calculate FID between real and generated features
    mu_real = real_feat.mean(axis = 0)
    sigma_real = np.cov(real_feat, rowvar = False)
    mu_gen = gen_feat.mean(axis = 0)
    sigma_gen = np.cov(gen_feat, rowvar = False)
    
    diff = mu_real - mu_gen
    covmean = linalg.sqrtm(sigma_real.dot(sigma_gen))

    # Numerical error might give slight imaginary component
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    
    # FID = ||mu1 - mu2||^2 + Tr(sigma1 + sigma2 - 2*covmean)
    fid = diff.dot(diff) + np.trace(sigma_real + sigma_gen - 2 * covmean)
    return fid

def feat_extractor(images, batch_size=64, device = 'cuda'):
    # Use pretrained InceptionV3 to extract features
    inception = torchvision.models.inception_v3(pretrained=True, transform_input=False).to(device)
    inception.fc = torch.nn.Identity()  # Remove final classification layer
    inception.eval()

    feats = []
    with torch.no_grad():
        for i in tqdm(range(0, len(images), batch_size), desc="Extracting features"):
            batch = images[i:i+batch_size].to(device)
            
            # Resize 28x28 -> 299x299, grayscale -> RGB
            batch = torch.nn.functional.interpolate(batch, size=(299, 299), mode='bilinear')
            batch = batch.repeat(1, 3, 1, 1) if batch.shape[1] == 1 else batch
            batch = (batch - 0.5) / 0.5
            
            feat = inception(batch).cpu().numpy()
            feats.append(feat)
    return np.concatenate(feats)

def precision_recall(real_feat, gen_feat, k=10):
    # Calculate Precision and Recall using k-NN
    model1 = NearestNeighbors(n_neighbors=k+1, metric = 'euclidean')
    model1.fit(real_feat)

    distances, _ = model1.kneighbors(real_feat) 
    radius = distances[:, -1] 

    # Precision
    gen_to_real_dist, gen_to_real_idx = model1.kneighbors(gen_feat, n_neighbors=1)
    precision = (gen_to_real_dist[:, 0] <= radius[gen_to_real_idx[:, 0]]).mean()

    # Recall
    model2 = NearestNeighbors(n_neighbors=1, metric = 'euclidean')
    model2.fit(gen_feat)
    real_to_gen_dist, real_to_gen_idx = model2.kneighbors(real_feat, n_neighbors=1)
    recall = (real_to_gen_dist[:, 0] <= radius).mean()

    return precision, recall

# load MNIST test set
def load_mnist_test(data_path='data'):
    dataset = torchvision.datasets.MNIST(
        root='./data', train=False, download=True,
        transform=torchvision.transforms.ToTensor()
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=1000, shuffle=False)
    images = torch.cat([batch for batch, _ in loader])
    return images

def load_samples(dir_path = 'samples', n_samples=10000):
    images = []
    for i in tqdm(range(n_samples), desc="Loading samples"):
        img_path = os.path.join(dir_path, f'{i}.png')
        # error handling
        if not os.path.exists(img_path):
            break
        img = Image.open(img_path).convert('L')
        img = torchvision.transforms.ToTensor()(img)
        images.append(img)
    images = torch.stack(images)
    return images

if __name__ == '__main__':
    sample_dir = 'samples_latentGA'  # Change this to evaluate different methods
    batch_size = 128
    k = 3
    n_samples = 10000
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    real_imgs = load_mnist_test()
    real_feat = feat_extractor(real_imgs, batch_size=batch_size, device=device)
    gen_imgs = load_samples(dir_path=sample_dir, n_samples=n_samples)
    gen_feat = feat_extractor(gen_imgs, batch_size=batch_size, device=device)

    fid = FID(real_feat, gen_feat)
    precision, recall = precision_recall(real_feat, gen_feat, k=k)

    print(f'FID: {fid}')
    print(f'Precision: {precision}')
    print(f'Recall: {recall}')

'''
Zion results:
FID: 234.23811920245527
Precision: 0.0
Recall: 0.0


Default results using vanillaGAN:
FID: 201.54839593199688
Precision: 0.0106
Recall: 0.0013


Default results but increase n_epochs from 10 to 30
FID: 121.19894660721509
Precision: 0.0723
Recall: 0.0209

Loss evaluate revealed that baseline GAN collapsed at 4 epochs. At epoch 4 and above, G loss = 100, D loss = 0, the models have collapsed.
Default but n_epochs from 10 to 50:
FID: 423.8389604068891
Precision: 0.0
Recall: 0.0
This shows that the models collapsed early and any further training is useless.

Trying train with small epochs: n_epochs = 3, since it's not converged and very early, so it also got bad results.
FID: 423.68834816710773
Precision: 0.0
Recall: 0.0

Add label smoothing and gradient clipping, n_epochs from 10 to 20. Showed first signs of non collapse.
Epoch 1/20: 100%|██████████████████████████████| 938/938 [00:08<00:00, 105.46it/s, D_loss=0.7668, G_loss=2.7114]
Epoch 2/20: 100%|██████████████████████████████| 938/938 [00:06<00:00, 151.01it/s, D_loss=0.7398, G_loss=3.3433]
Epoch 3/20: 100%|██████████████████████████████| 938/938 [00:06<00:00, 149.38it/s, D_loss=0.9129, G_loss=1.8841]
Epoch 4/20: 100%|██████████████████████████████| 938/938 [00:05<00:00, 167.74it/s, D_loss=1.3222, G_loss=1.1098]
Epoch 5/20: 100%|██████████████████████████████| 938/938 [00:05<00:00, 174.05it/s, D_loss=1.0691, G_loss=1.3391]
Epoch 6/20: 100%|██████████████████████████████| 938/938 [00:05<00:00, 175.17it/s, D_loss=0.7302, G_loss=2.6822]
Epoch 7/20: 100%|██████████████████████████████| 938/938 [00:05<00:00, 174.55it/s, D_loss=1.2228, G_loss=1.0012]
Epoch 8/20: 100%|██████████████████████████████| 938/938 [00:05<00:00, 168.36it/s, D_loss=0.8057, G_loss=1.9455]
Epoch 9/20: 100%|██████████████████████████████| 938/938 [00:05<00:00, 176.25it/s, D_loss=0.8617, G_loss=2.1227]
Epoch 10/20: 100%|█████████████████████████████| 938/938 [00:07<00:00, 129.82it/s, D_loss=0.8010, G_loss=2.0737]
Epoch 11/20: 100%|█████████████████████████████| 938/938 [00:06<00:00, 149.92it/s, D_loss=0.9389, G_loss=2.0624]
Epoch 12/20: 100%|█████████████████████████████| 938/938 [00:05<00:00, 173.78it/s, D_loss=0.8581, G_loss=2.2055]
Epoch 13/20: 100%|█████████████████████████████| 938/938 [00:06<00:00, 146.61it/s, D_loss=1.6121, G_loss=1.1841]
Epoch 14/20: 100%|█████████████████████████████| 938/938 [00:07<00:00, 122.35it/s, D_loss=0.9582, G_loss=2.0405]
Epoch 15/20: 100%|█████████████████████████████| 938/938 [00:05<00:00, 168.24it/s, D_loss=0.8648, G_loss=1.5713]
Epoch 16/20: 100%|█████████████████████████████| 938/938 [00:05<00:00, 161.14it/s, D_loss=1.0167, G_loss=1.6141]
Epoch 17/20: 100%|█████████████████████████████| 938/938 [00:05<00:00, 163.28it/s, D_loss=1.0537, G_loss=1.4327]
Epoch 18/20: 100%|█████████████████████████████| 938/938 [00:05<00:00, 166.80it/s, D_loss=1.3845, G_loss=0.9716]
Epoch 19/20: 100%|█████████████████████████████| 938/938 [00:06<00:00, 152.10it/s, D_loss=1.6765, G_loss=1.3418]
Epoch 20/20: 100%|█████████████████████████████| 938/938 [00:05<00:00, 167.19it/s, D_loss=1.1857, G_loss=1.0812]

FID: 151.151054740149
Precision: 0.0694
Recall: 0.0049
And accordingly, it showed better results.

Label smoothing and grad clip but n_epochs to 40: 
FID: 89.32508203152285
Precision: 0.1014
Recall: 0.0617
Got best results so far.

Try to train even longer: 
To n_epochs = 100
Epoch 98/100: 100%|████████████████████████████| 938/938 [00:05<00:00, 167.64it/s, D_loss=1.0476, G_loss=1.0717]
Epoch 99/100: 100%|████████████████████████████| 938/938 [00:05<00:00, 156.95it/s, D_loss=1.2073, G_loss=1.1595]
Epoch 100/100: 100%|███████████████████████████| 938/938 [00:05<00:00, 177.30it/s, D_loss=1.2699, G_loss=1.2753]
FID: 53.55721929826868
Precision: 0.1875
Recall: 0.1795
Drastic improvement by training longer!

I wonder - what is the limit for this?
Images showed first sign of quality too.

Try even longer: n_epochs = 200
FID: 49.59930868411883
Precision: 0.2771
Recall: 0.2778
Most images are clearly digits now.

Oh, using latentGA with vanillaGAN slightly degraded FID but also precision and recall:
FID: 47.58667105212941
Precision: 0.2638
Recall: 0.2589

LSGAN, with n_epochs = 10, and discriminator still with sigmoid output:
FID: 370.6992953271262
Precision: 0.0
Recall: 0.0

LSGAN with n_epochs = 10, discriminator without sigmoid. 
Also slow down update D per 3 batches, 
reduce D learning rate to 0.01 of G lr.
FID: 359.44162035131654
Precision: 0.0
Recall: 0.0

LSGAN with n_epochs = 100, discriminator without sigmoid.
slow down to 0.005 of G lr.
FID: 307.5389413883167
Precision: 0.0
Recall: 0.0

LSGAN with n_epochs = 100, same discriminator but with dropout layers + spectral norm.
Use label smoothing and grad clip too.
and lr for D is 0.1 of G lr.
Extensive hyperparameter tuning.
FID: 66.62349451612502
Precision: 0.1412
Recall: 0.1043

WGAN-GP, n_epochs = 50, n_critic = 5, lambda_gp = 10
FID: 71.97895430302876
Precision: 0.1466
Recall: 0.1036

WGAN-GP, n_epochs = 100, n_critic = 10, lambda_gp = 50. Further tuning.
FID: 58.53488783877563
Precision: 0.1517
Recall: 0.1576

WGAN-GP, untuned:
FID: 58.53488783877563
Precision: 0.1517
Recall: 0.1576

WGAN-GP, un-tuned + Latent Sampling with latentRS 
FID: 231.1974193125788
Precision: 0.2623
Recall: 0.0428
All 1!

With latentGA
FID: 61.63314232358955
Precision: 0.1551
Recall: 0.1125

With baseline
FID: 64.31430237246931
Precision: 0.1503
Recall: 0.1172


'''
