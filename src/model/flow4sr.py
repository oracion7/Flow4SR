import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.base.abstract import GenerativeSequentialRecommender
from modules import BidirectionalTransformer


class Flow4SRModel(GenerativeSequentialRecommender):
    """
    Flow-based Sequential Recommender Model.

    This model implements Behavior-Conditioned Flow Matching: a Conditional
    Flow Matching (CFM) framework that learns the transformation from the
    behavior-guided prior (x0) to the target item embedding (x1).
    """

    def __init__(self, args):
        super().__init__(args)
        self.args = args

        # Sequence encoder (phi): bidirectional Transformer for behavior encoding
        self.sequence_encoder = BidirectionalTransformer(args)
        self.item_embeddings = self.sequence_encoder.item_embeddings

        # Flow model (f_theta): AdaLN-based flow model for vector field learning
        self.flow_model = AdaLNFlowModel(args)

        # Balancing coefficient lambda for the representation alignment loss (L_ce)
        self.lambda_ce = args.lambda_ce

        # Number of Euler integration steps (N) for inference
        self.euler_steps = args.euler_steps

    def get_behavior_prior(self, input_ids):
        """
        Construct the behavior-guided prior x0 from the input sequence.

        Args:
            input_ids: Input sequence of item IDs [batch_size, seq_len]

        Returns:
            x0: The behavior-guided prior [batch_size, hidden_size]
        """
        seq_output = self.sequence_encoder(input_ids)
        # Extract the final hidden state: x0 = h_{n-1}
        x0 = seq_output[:, -1, :]
        return x0

    def forward(self, input_ids, target_ids):
        """
        Forward pass for training.

        Args:
            input_ids: Input sequence of item IDs [batch_size, seq_len]
            target_ids: Target item IDs [batch_size]

        Returns:
            x1_hat: Predicted target item embedding [batch_size, hidden_size]
            x0: The behavior-guided prior [batch_size, hidden_size]
            x1: Ground truth target item embedding [batch_size, hidden_size]
        """
        # 1. Construct the behavior-guided prior x0
        x0 = self.get_behavior_prior(input_ids)

        # 2. Get target item embedding x1
        x1 = self.item_embeddings(target_ids)

        batch_size = x0.size(0)
        device = x0.device

        # 3. Sample time t uniformly from [0, 1]
        t = torch.rand(batch_size, device=device).unsqueeze(1)  # [batch_size, 1]

        # 4. Construct xt using linear interpolation: xt = (1-t)*x0 + t*x1
        xt = (1 - t) * x0 + t * x1

        # 5. Predict x1 using the flow model: x1_hat = f_theta(xt, t, x0)
        # Note: t is [batch_size, 1], flow_model will handle the shape internally
        x1_hat = self.flow_model(xt, t, x0)

        return x1_hat, x0, x1

    def calculate_loss(self, input_ids, target_ids, neg_answers, same_target, user_ids):
        """
        Calculate the total loss for training.

        Args:
            input_ids: Input sequence of item IDs [batch_size, seq_len]
            target_ids: Target item IDs [batch_size]
            neg_answers: Negative samples (unused in this implementation)
            same_target: Whether same target (unused in this implementation)
            user_ids: User IDs (unused in this implementation)

        Returns:
            loss: Total joint objective L = L_cfm + lambda * L_ce
        """
        x1_hat, x0, x1 = self.forward(input_ids, target_ids)

        # Conditional flow matching loss (L_cfm): MSE between the predicted and
        # ground-truth target item embeddings
        loss_cfm = F.mse_loss(x1_hat, x1)

        # Representation alignment loss (L_ce): cross-entropy over the full item
        # set using the behavior-guided prior, which prevents embedding collapse
        all_items = self.item_embeddings.weight  # [item_size, hidden_size]
        # [batch_size, item_size]
        logits = torch.matmul(x0, all_items.transpose(0, 1))
        loss_ce = F.cross_entropy(logits, target_ids)

        # Joint optimization: L = L_cfm + lambda * L_ce
        loss = loss_cfm + self.lambda_ce * loss_ce

        return loss

    def predict_full(self, input_ids, user_ids):
        """
        Full inference procedure using Euler integration.

        Starting from the behavior-guided prior x0, iteratively apply the flow
        model to transform to x1 through N discrete Euler steps along the
        learned straight trajectory.

        Args:
            input_ids: Input sequence of item IDs [batch_size, seq_len]

        Returns:
            scores: Item recommendation scores [batch_size, item_size]
        """
        # Initialize: start from the behavior-guided prior
        x0 = self.get_behavior_prior(input_ids)
        xt = x0.clone()

        batch_size = xt.size(0)
        device = xt.device
        N = self.euler_steps
        dt = 1.0 / N  # Discrete time step size: Delta t = 1/N

        # Euler integration: iterate from t=0 to t=1
        for i in range(N):
            t_value = i / N  # Current time step in [0, 1]
            t = torch.full((batch_size,), t_value, device=device)  # [batch_size]

            # Predict the target terminus at the current time step
            x1_pred = self.flow_model(xt, t, x0)

            # Stop at the last step
            if i == N - 1:
                break

            # Euler step: derive the predicted vector field and update xt
            # v_t = (x1_pred - xt) / (1 - t)
            vt = (x1_pred - xt) / (1 - t_value + 1e-8)
            # Update: xt = xt + v_t * dt
            xt = xt + vt * dt

        # Final state approximates the target item embedding x1_hat
        x1_hat = xt
        all_items = self.item_embeddings.weight
        # [batch_size, item_size]
        scores = torch.matmul(x1_hat, all_items.transpose(0, 1))

        return scores


class AdaLNFlowModel(nn.Module):
    """
    AdaLN-based Flow Model (f_theta).

    The flow model predicts the target embedding x1_hat from the interpolated
    state xt, conditioned on the behavior-guided prior x0 and the timestep t
    (vector field parameterization via AdaLN-Zero).

    Architecture:
        - Timestep embedding Embed(t) via TimeProjMLP
        - Condition projection for x0
        - A stack of L AdaLN-Zero blocks with adaptive normalization
        - Final adaptive layer normalization and output head

    Args:
        args: Configuration object containing:
            - hidden_size: Dimension of embeddings
            - adaln_blocks: Number of AdaLN-Zero blocks (L)
            - flow_dropout_prob: Dropout probability
    """

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.hidden_size = args.hidden_size

        # 1. Preprocessing of time and conditions
        self.time_mlp = TimeProjMLP(args)

        # Map x0 to the same dimension as the timestep embedding
        self.cond_proj = nn.Linear(args.hidden_size, args.hidden_size)

        # 2. Backbone network
        self.blocks = nn.ModuleList(
            [AdaLNBlock(args) for _ in range(args.adaln_blocks)]
        )

        # 3. Final output layer
        self.final_norm = nn.LayerNorm(args.hidden_size, elementwise_affine=False)
        self.final_ada_lin = nn.Sequential(
            nn.SiLU(),
            nn.Linear(args.hidden_size, 2 * args.hidden_size),  # scale, shift
        )
        self.head = nn.Linear(args.hidden_size, args.hidden_size)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)

    def forward(self, xt, t, x0):
        # --- 1. Construct the global condition vector c ---
        t_emb = self.time_mlp(t)  # [B, dim]
        cond_emb = self.cond_proj(x0)  # [B, dim]

        # Add time and condition (referencing DiT design, addition is more compact and usually works better than concatenation)
        c = t_emb + cond_emb  # [B, dim]

        # --- 2. Pass through the stack of AdaLN-Zero blocks ---
        # z^(0) = xt
        z = xt
        for block in self.blocks:
            z = block(z, c)

        # --- 3. Final output ---
        # The last layer also undergoes AdaLN processing
        c_final = self.final_ada_lin(c)
        scale, shift = c_final.chunk(2, dim=1)

        z = self.final_norm(z)
        z = z * (1 + scale) + shift
        x1_hat = self.head(z)

        return x1_hat


class AdaLNBlock(nn.Module):
    """
    AdaLN-Zero block.

    Each block regresses the modulation parameters from the global condition
    vector c and applies them to the normalized features, following
    z^(l+1) = z^(l) + alpha * FFN(Norm(z^(l)) * (1 + gamma) + beta).
    """

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.hidden_size = args.hidden_size
        self.dropout = nn.Dropout(args.flow_dropout_prob)

        # Standard LayerNorm, but in AdaLN we manually predict affine parameters, so disable built-in parameters here
        self.norm1 = nn.LayerNorm(args.hidden_size, elementwise_affine=False)

        # Feed-Forward Network (FFN)
        self.ffn = nn.Sequential(
            nn.Linear(args.hidden_size, args.hidden_size * 2),
            nn.SiLU(),
            nn.Linear(args.hidden_size * 2, args.hidden_size),
        )

        # AdaLN Core: Predict (scale, shift, gate) based on condition c,
        # corresponding to (gamma, beta, alpha) in the paper:
        # scale (gamma) and shift (beta) are used to modulate Norm
        # gate (alpha) controls the strength of residual connection (Zero-init strategy)
        self.ada_lin = nn.Sequential(
            nn.SiLU(), nn.Linear(args.hidden_size, 3 * args.hidden_size)
        )

        # Zero-initialize gate parameters, which is crucial for stability in diffusion/flow models
        # Makes the Block approximate an identity mapping at the start of training
        with torch.no_grad():
            self.ada_lin[-1].weight.zero_()
            self.ada_lin[-1].bias.zero_()

    def forward(self, z, c):
        # z: [B, dim] (intermediate feature representation z^(l))
        # c: [B, dim] (global condition vector)

        # 1. Generate modulation parameters
        chunks = self.ada_lin(c).chunk(3, dim=1)
        scale, shift, gate = chunks[0], chunks[1], chunks[2]

        # 2. Modulate (Normalize -> Scale -> Shift)
        z_norm = self.norm1(z)
        z_modulated = z_norm * (1 + scale) + shift

        # 3. Apply FFN
        h = self.ffn(z_modulated)
        h = self.dropout(h)

        # 4. Gated Residual Connection
        # z^(l+1) = z^(l) + gate * FFN(AdaLN(z^(l)))
        return z + gate * h


class TimeProjMLP(nn.Module):
    """
    Timestep embedding Embed(t): converts scalar timesteps into high-dimensional embeddings.

    Uses sinusoidal positional encoding followed by a two-layer MLP with SiLU activation.
    This allows the model to effectively condition on continuous time values in the flow matching process.
    """

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.net = nn.Sequential(
            nn.Linear(args.hidden_size, args.hidden_size),
            nn.SiLU(),
            nn.Linear(args.hidden_size, args.hidden_size),
        )

    def get_sinusoidal_embeddings(self, timesteps, embedding_dim):
        assert len(timesteps.shape) == 1, (
            f"Expected 1D timesteps, got {timesteps.shape}"
        )
        half_dim = embedding_dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(
            torch.arange(half_dim, dtype=torch.float32, device=timesteps.device) * -emb
        )
        emb = timesteps[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        if embedding_dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb

    def forward(self, t):
        # Explicitly require t to be a 1D tensor of shape [B]
        if t.dim() == 2 and t.size(-1) == 1:
            t = t.squeeze(-1)  # Fix potential broadcasting error
        assert t.dim() == 1, (
            f"Time tensor must be 1D after squeeze, got shape {t.shape}"
        )

        t_emb = self.get_sinusoidal_embeddings(t, self.args.hidden_size)
        return self.net(t_emb)
