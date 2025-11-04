import torch
import torch.optim as optim
import argparse
from tqdm import tqdm
from model import Generator, Critic, ImportanceNet, Discriminator

# Function to train the importance network
def train_importance_net(G, D, w_phi, optimizer, device, batch_size=256, 
                        lambda1=1.0, lambda2=0.1, m=10.0, delta=0.0):
    """
    Train importance network w_phi(z) using frozen G and C.
    
    Loss: -E[w(z) * (C(G(z)) - δ)] + λ1*(E[w(z)] - 1)^2 + λ2*E[max(0, w(z)-m)^2]
    
    We want to MAXIMIZE: E[w(z) * (C(G(z)) - δ)] - λ1*(E[w(z)] - 1)^2 - λ2*E[max(0, w(z)-m)^2]
    So we MINIMIZE the negative of this objective.
    
    Args:
        G: Frozen generator
        C: Frozen critic
        w_phi: Importance network to train
        lambda1: Self-normalization penalty weight
        lambda2: Soft-clipping penalty weight  
        m: Maximum weight threshold
        delta: Baseline reward constant (use running average of C scores)
    """
    w_phi.train()
    
    # Sample latent vectors
    z = torch.randn(batch_size, 100, device=device)
    
    # Get importance weights
    weights = w_phi(z)
    
    # Generate images and get critic scores
    with torch.no_grad():
        fake_images = G(z)
        critic_scores = D(fake_images)
    
    # Term 1: Reward term (maximize weighted critic scores)
    reward_term = (weights * (critic_scores - delta)).mean()
    
    # Term 2: Self-normalization (enforce E[w(z)] ≈ 1)
    mean_weight = weights.mean()
    norm_penalty = lambda1 * (mean_weight - 1.0) ** 2
    
    # Term 3: Soft-clipping (prevent extreme weights)
    # Use ReLU for clarity: max(0, w-m) = ReLU(w-m)
    clip_penalty = lambda2 * (torch.relu(weights - m) ** 2).mean()
    
    # Total loss (minimize negative reward + penalties)
    loss = -reward_term + norm_penalty + clip_penalty
    
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(w_phi.parameters(), max_norm=1.0)
    optimizer.step()
    
    # Return statistics
    with torch.no_grad():
        weight_stats = {
            'min': weights.min().item(),
            'max': weights.max().item(),
            'std': weights.std().item()
        }
    
    return (loss.item(), reward_term.item(), mean_weight.item(), 
            critic_scores.mean().item(), weight_stats)


class RunningAverage:
    """Helper class to compute running average of critic scores for delta."""
    def __init__(self, momentum=0.99):
        self.momentum = momentum
        self.value = None
    
    def update(self, new_value):
        if self.value is None:
            self.value = new_value
        else:
            self.value = self.momentum * self.value + (1 - self.momentum) * new_value
        return self.value


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train Importance Network for Latent Reweighting')
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lambda1", type=float, default=1.0, help="Self-normalization penalty")
    parser.add_argument("--lambda2", type=float, default=0.1, help="Soft-clipping penalty")
    parser.add_argument("--m", type=float, default=10.0, help="Max weight threshold")
    parser.add_argument("--use_delta", action='store_true', help="Use running avg as baseline")
    parser.add_argument("--checkpoint_dir", type=str, default='checkpoints_wgan')
    parser.add_argument("--gan_type", type=str, default="wgangp", 
                   choices=["vanilla", "lsgan", "wgangp"],
                   help="Type of GAN used")
    args = parser.parse_args()
    

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load frozen G and discriminator/critic
    print("Loading frozen Generator and Discriminator/Critic...")
    mnist_dim = 784
    G = Generator(g_output_dim=mnist_dim).to(device)

    if args.gan_type == "vanilla":
        D = Discriminator(mnist_dim).to(device)
        delta = 0.5  # Vanilla GAN outputs [0,1]
    elif args.gan_type == "lsgan":
        from model import DiscriminatorLSGAN
        D = DiscriminatorLSGAN(mnist_dim).to(device)
        delta = 0.5
    elif args.gan_type == "wgangp":
        D = Critic(mnist_dim).to(device)
        delta = 0.0  # WGAN-GP outputs unbounded

    
    # Load checkpoints
    G.load_state_dict(torch.load(f'{args.checkpoint_dir}/G.pth', map_location=device))
    D.load_state_dict(torch.load(f'{args.checkpoint_dir}/D.pth', map_location=device))

    G.eval()
    D.eval()
    for param in G.parameters():
        param.requires_grad = False
    for param in D.parameters():
        param.requires_grad = False
    
    print("Models loaded and frozen.")

    # Create importance network
    w_phi = ImportanceNet(latent_dim=100).to(device)
    optimizer = optim.Adam(w_phi.parameters(), lr=args.lr)

    # Initialize running average for delta
    running_avg = RunningAverage(momentum=0.99) if args.use_delta else None

    print("Training Importance Network...")
    for epoch in range(1, args.epochs + 1):
        n_batches = 100  # Number of batches per epoch
        pbar = tqdm(range(n_batches), desc=f"Epoch {epoch}/{args.epochs}")
        
        epoch_loss = 0
        epoch_reward = 0
        epoch_mean_weight = 0
        epoch_critic_score = 0
        
        for _ in pbar:
            # Get current delta
            delta = running_avg.value if (running_avg and running_avg.value is not None) else 0.0
            
            loss, reward, mean_w, critic_score, weight_stats = train_importance_net(
                G, D, w_phi, optimizer, device,
                args.batch_size, args.lambda1, args.lambda2, args.m, delta
            )
            
            # Update running average
            if running_avg:
                running_avg.update(critic_score)
            
            epoch_loss += loss
            epoch_reward += reward
            epoch_mean_weight += mean_w
            epoch_critic_score += critic_score
            
            pbar.set_postfix(
                loss=f'{loss:.4f}',
                reward=f'{reward:.4f}',
                mean_w=f'{mean_w:.4f}',
                w_max=f'{weight_stats["max"]:.2f}'
            )
        
        avg_loss = epoch_loss / n_batches
        avg_reward = epoch_reward / n_batches
        avg_mean_w = epoch_mean_weight / n_batches
        avg_critic = epoch_critic_score / n_batches
        
        print(f"Epoch {epoch}: Loss={avg_loss:.4f}, Reward={avg_reward:.4f}, "
              f"Mean_w={avg_mean_w:.4f}, Critic={avg_critic:.4f}")
        
        if running_avg:
            print(f"  Delta (running avg): {running_avg.value:.4f}")
        
        # Save checkpoint
        if epoch % 10 == 0:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': w_phi.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'delta': running_avg.value if running_avg else 0.0
            }
            torch.save(checkpoint, f'{args.checkpoint_dir}/importance_net_epoch{epoch}.pth')
    
    # Save final model
    torch.save(w_phi.state_dict(), f'{args.checkpoint_dir}/importance_net.pth')
    print("Training done.")