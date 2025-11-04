import torch 
import torchvision 
import numpy as np 
from scipy import linalg
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm
from PIL import Image 
import os 

def FID(real_feat, gen_feat):
    mu_real = real_feat.mean(axis=0)
    sigma_real = np.cov(real_feat, rowvar=False)
    mu_gen = gen_feat.mean(axis=0)
    sigma_gen = np.cov(gen_feat, rowvar=False)
    
    diff = mu_real - mu_gen
    covmean = linalg.sqrtm(sigma_real.dot(sigma_gen))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    
    fid = diff.dot(diff) + np.trace(sigma_real + sigma_gen - 2 * covmean)
    return fid

def feat_extractor(images, batch_size=256, device='cuda'):
    inception = torchvision.models.inception_v3(pretrained=True, transform_input=False).to(device)
    inception.fc = torch.nn.Identity()
    inception.eval()

    feats = []
    with torch.no_grad():
        for i in tqdm(range(0, len(images), batch_size), desc="Extracting features"):
            batch = images[i:i+batch_size].to(device)
            batch = torch.nn.functional.interpolate(batch, size=(299, 299), mode='bilinear')
            batch = batch.repeat(1, 3, 1, 1) if batch.shape[1] == 1 else batch
            batch = (batch - 0.5) / 0.5
            feat = inception(batch).cpu().numpy()
            feats.append(feat)
    return np.concatenate(feats)

def precision_recall(real_feat, gen_feat, k=5):
    model1 = NearestNeighbors(n_neighbors=k+1, metric='euclidean')
    model1.fit(real_feat)
    distances, _ = model1.kneighbors(real_feat) 
    radius = distances[:, -1] 

    gen_to_real_dist, gen_to_real_idx = model1.kneighbors(gen_feat, n_neighbors=1)
    precision = (gen_to_real_dist[:, 0] <= radius[gen_to_real_idx[:, 0]]).mean()

    model2 = NearestNeighbors(n_neighbors=1, metric='euclidean')
    model2.fit(gen_feat)
    real_to_gen_dist, real_to_gen_idx = model2.kneighbors(real_feat, n_neighbors=1)
    recall = (real_to_gen_dist[:, 0] <= radius).mean()

    return precision, recall

def load_mnist_train(data_path='data'):
    dataset = torchvision.datasets.MNIST(
        root=data_path, train=True, download=True,
        transform=torchvision.transforms.ToTensor()
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=1000, shuffle=False)
    images = torch.cat([batch for batch, _ in loader])
    return images

def load_samples(dir_path='samples', n_samples=50000):
    images = []
    for i in tqdm(range(n_samples), desc="Loading samples"):
        img_path = os.path.join(dir_path, f'{i}.png')
        if not os.path.exists(img_path):
            break
        img = Image.open(img_path).convert('L')
        img = torchvision.transforms.ToTensor()(img)
        images.append(img)
    return torch.stack(images)

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    real_imgs = load_mnist_train()
    real_feat = feat_extractor(real_imgs, batch_size=256, device=device)
    
    gen_imgs = load_samples(dir_path='samples', n_samples=50000)
    gen_feat = feat_extractor(gen_imgs, batch_size=256, device=device)

    fid = FID(real_feat, gen_feat)
    precision, recall = precision_recall(real_feat, gen_feat, k=5)

    print(f'FID: {fid}')
    print(f'Precision: {precision}')
    print(f'Recall: {recall}')


'''
WGAN-GP 100 epochs with tuned:
FID: 58.790708663079236
Precision: 0.1785
Recall: 0.06403333333333333


'''