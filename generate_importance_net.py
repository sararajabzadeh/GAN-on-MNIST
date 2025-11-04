import torch
import torchvision
import os
import argparse
from tqdm import tqdm
from model import Generator, ImportanceNet

def sample_latentRS(G, w_phi, device, batch_size=1, max_attempts=100):
    """
    Latent Rejection Sampling: Check z in latent space before generating.
    
    Algorithm:
    1. Estimate max weight w_bar from a large batch
    2. Loop: sample z, compute w(z), accept with probability w(z)/w_bar
    3. Only generate G(z) when z is accepted (efficient!)
    
    Note: More efficient batch-wise implementation.
    """
    # Estimate max weight with larger batch
    with torch.no_grad():
        z_batch = torch.randn(1000, 100, device=device)
        weights = w_phi(z_batch)
        w_bar = weights.max().item() * 1.1  # Add 10% margin for safety
    
    accepted_z = []
    attempts = 0
    max_total_attempts = max_attempts * batch_size
    
    # Sample in small batches for efficiency
    sample_batch_size = min(batch_size * 2, 128)
    
    while len(accepted_z) < batch_size and attempts < max_total_attempts:
        # Sample batch of z
        z_candidates = torch.randn(sample_batch_size, 100, device=device)
        
        with torch.no_grad():
            weights = w_phi(z_candidates)
            accept_probs = weights.squeeze() / w_bar
            
            # Vectorized acceptance
            random_vals = torch.rand(sample_batch_size, device=device)
            accepted_mask = random_vals < accept_probs
            
            # Collect accepted samples
            if accepted_mask.any():
                accepted_z.append(z_candidates[accepted_mask])
        
        attempts += sample_batch_size
    
    if len(accepted_z) == 0:
        # Fallback: return regular samples if nothing accepted
        print("Warning: No samples accepted in rejection sampling, using baseline")
        z = torch.randn(batch_size, 100, device=device)
        with torch.no_grad():
            return G(z)
    
    # Concatenate and trim to exact batch_size
    accepted_z = torch.cat(accepted_z, dim=0)[:batch_size]
    
    # Generate images from accepted latents
    with torch.no_grad():
        return G(accepted_z)


def sample_latentGA(G, w_phi, device, batch_size=1, n_steps=50, epsilon=0.01):
    """
    Latent Gradient Ascent: Refine z in latent space before generating.
    
    Algorithm:
    1. Sample initial z0
    2. For n_steps: z_{t+1} = z_t + ε * ∇_z w(z_t)
    3. Generate G(z_final) only once at the end (efficient!)
    
    Corrected to avoid unnecessary detach/reattach cycles.
    """
    z = torch.randn(batch_size, 100, device=device)
    
    for step in range(n_steps):
        # Detach from previous computation graph and require grad for this step
        z = z.detach().requires_grad_(True)
        
        # Compute weight
        weight = w_phi(z)
        
        # Compute gradient of weight w.r.t. z
        grad = torch.autograd.grad(
            outputs=weight.sum(),
            inputs=z,
            create_graph=False
        )[0]
        
        # Update z (gradient ascent step)
        z = z + epsilon * grad
    
    # Generate image from refined latent (no grad needed)
    z = z.detach()
    with torch.no_grad():
        return G(z)


def sample_combined(G, w_phi, device, batch_size=1, n_steps=30, epsilon=0.01, 
                   max_rs_attempts=50):
    """
    Combined approach: latentGA followed by latentRS for extra quality control.
    
    CORRECTED: Now properly implements rejection sampling after gradient ascent.
    If rejection fails after max attempts, falls back to gradient ascent result.
    """
    # Phase 1: Gradient ascent to refine z
    z = torch.randn(batch_size, 100, device=device)
    
    for step in range(n_steps):
        z = z.detach().requires_grad_(True)
        weight = w_phi(z)
        grad = torch.autograd.grad(outputs=weight.sum(), inputs=z)[0]
        z = z + epsilon * grad
    
    z = z.detach()
    
    # Phase 2: Rejection sampling on refined z
    with torch.no_grad():
        # Estimate w_bar
        z_batch = torch.randn(1000, 100, device=device)
        weights = w_phi(z_batch)
        w_bar = weights.max().item() * 1.1
        
        # Compute acceptance probability for refined z
        weight = w_phi(z)
        accept_probs = weight.squeeze() / w_bar
        
        # Try to accept samples
        accepted_z = []
        for i in range(batch_size):
            accepted = False
            for attempt in range(max_rs_attempts):
                if torch.rand(1, device=device).item() < accept_probs[i].item():
                    accepted_z.append(z[i:i+1])
                    accepted = True
                    break
                # If not accepted, refine again with a few more gradient steps
                z_temp = z[i:i+1].detach().requires_grad_(True)
                for _ in range(5):
                    z_temp_copy = z_temp.detach().requires_grad_(True)
                    w_temp = w_phi(z_temp_copy)
                    g_temp = torch.autograd.grad(w_temp.sum(), z_temp_copy)[0]
                    z_temp = z_temp_copy + epsilon * g_temp
                z[i:i+1] = z_temp.detach()
                # Recompute acceptance prob
                accept_probs[i] = w_phi(z[i:i+1]).squeeze() / w_bar
            
            if not accepted:
                # Fallback: use the refined z even if not accepted
                accepted_z.append(z[i:i+1])
        
        final_z = torch.cat(accepted_z, dim=0)
        return G(final_z)


def sample_baseline(G, device, batch_size=1):
    """Standard baseline sampling without importance weighting."""
    z = torch.randn(batch_size, 100, device=device)
    with torch.no_grad():
        return G(z)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate with Latent Reweighting')
    parser.add_argument("--method", type=str, default="latentGA", 
                       choices=["baseline", "latentRS", "latentGA", "combined"],
                       help="Sampling method")
    parser.add_argument("--n_samples", type=int, default=10000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--n_steps", type=int, default=50, help="Steps for latentGA")
    parser.add_argument("--epsilon", type=float, default=0.01, help="Step size for latentGA")
    parser.add_argument("--checkpoint_dir", type=str, default='checkpoints')
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load models
    print('Loading models...')
    mnist_dim = 784
    G = Generator(g_output_dim=mnist_dim).to(device)
    G.load_state_dict(torch.load(f'{args.checkpoint_dir}/G.pth', map_location=device))
    G.eval()

    w_phi = None
    if args.method != "baseline":
        w_phi = ImportanceNet(latent_dim=100).to(device)
        w_phi.load_state_dict(torch.load(f'{args.checkpoint_dir}/importance_net.pth', 
                                         map_location=device))
        w_phi.eval()
        print('Importance network loaded.')
    
    print(f'Models loaded. Using method: {args.method}')

    # Generate samples
    output_dir = f'samples_{args.method}'
    os.makedirs(output_dir, exist_ok=True)
    n_samples = 0
    
    print(f'Generating {args.n_samples} samples...')
    pbar = tqdm(total=args.n_samples)
    
    while n_samples < args.n_samples:
        current_batch_size = min(args.batch_size, args.n_samples - n_samples)
        
        # Generate based on method
        if args.method == "baseline":
            x = sample_baseline(G, device, current_batch_size)
        elif args.method == "latentRS":
            x = sample_latentRS(G, w_phi, device, current_batch_size)
        elif args.method == "latentGA":
            x = sample_latentGA(G, w_phi, device, current_batch_size, 
                               args.n_steps, args.epsilon)
        elif args.method == "combined":
            x = sample_combined(G, w_phi, device, current_batch_size, 
                              args.n_steps, args.epsilon)
        
        x = x.reshape(-1, 28, 28)
        
        # Save individual images
        for k in range(x.shape[0]):
            torchvision.utils.save_image(
                x[k:k+1], 
                os.path.join(output_dir, f'{n_samples}.png')
            )
            n_samples += 1
            pbar.update(1)
    
    pbar.close()
    print(f'Generated {n_samples} samples using {args.method} in {output_dir}/')