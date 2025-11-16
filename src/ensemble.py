"""
Ensemble Framework for Time Series Encoders
Combines multiple diverse encoders for improved performance
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import importlib
from types import SimpleNamespace


class AverageFusion(nn.Module):
    """Simple average of encoder outputs"""
    def __init__(self):
        super().__init__()

    def forward(self, encoder_outputs):
        """
        Args:
            encoder_outputs: List of [B, D] tensors from each encoder
        Returns:
            [B, D] fused representation
        """
        return torch.stack(encoder_outputs, dim=0).mean(dim=0)


class WeightedAverageFusion(nn.Module):
    """Weighted average with learnable or fixed weights"""
    def __init__(self, num_encoders, weights=None, learnable=False):
        super().__init__()
        if weights is not None:
            # Use provided weights
            self.weights = nn.Parameter(torch.tensor(weights, dtype=torch.float32), requires_grad=learnable)
        else:
            # Initialize equal weights
            self.weights = nn.Parameter(torch.ones(num_encoders) / num_encoders, requires_grad=learnable)

    def forward(self, encoder_outputs):
        """
        Args:
            encoder_outputs: List of [B, D] tensors from each encoder
        Returns:
            [B, D] fused representation
        """
        # Normalize weights to sum to 1
        weights_normalized = F.softmax(self.weights, dim=0)

        # Weighted sum
        stacked = torch.stack(encoder_outputs, dim=0)  # [N, B, D]
        weighted = stacked * weights_normalized.view(-1, 1, 1)  # [N, B, D]
        return weighted.sum(dim=0)  # [B, D]


class AttentionFusion(nn.Module):
    """Attention-based fusion of encoder outputs"""
    def __init__(self, encoder_dim, hidden_dim=64):
        super().__init__()
        self.encoder_dim = encoder_dim

        # Attention network
        self.attention = nn.Sequential(
            nn.Linear(encoder_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, encoder_outputs):
        """
        Args:
            encoder_outputs: List of [B, D] tensors from each encoder
        Returns:
            [B, D] fused representation
        """
        # Stack encoders: [N, B, D]
        stacked = torch.stack(encoder_outputs, dim=0)
        N, B, D = stacked.shape

        # Compute attention scores for each encoder
        # Reshape to [N*B, D] for attention network
        stacked_reshaped = stacked.view(N * B, D)
        attention_scores = self.attention(stacked_reshaped)  # [N*B, 1]
        attention_scores = attention_scores.view(N, B, 1)  # [N, B, 1]

        # Apply softmax across encoders
        attention_weights = F.softmax(attention_scores, dim=0)  # [N, B, 1]

        # Weighted sum
        fused = (stacked * attention_weights).sum(dim=0)  # [B, D]

        return fused


class StackingFusion(nn.Module):
    """Stacking ensemble with a meta-learner"""
    def __init__(self, num_encoders, encoder_dim, hidden_dim=128, dropout=0.3):
        super().__init__()
        self.num_encoders = num_encoders
        self.encoder_dim = encoder_dim

        # Meta-learner: MLP that takes concatenated encoder outputs
        self.meta_learner = nn.Sequential(
            nn.Linear(num_encoders * encoder_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, encoder_dim)
        )

    def forward(self, encoder_outputs):
        """
        Args:
            encoder_outputs: List of [B, D] tensors from each encoder
        Returns:
            [B, D] fused representation
        """
        # Concatenate all encoder outputs
        concatenated = torch.cat(encoder_outputs, dim=1)  # [B, N*D]

        # Pass through meta-learner
        fused = self.meta_learner(concatenated)  # [B, D]

        return fused


class EncoderEnsemble(nn.Module):
    """
    Ensemble of diverse time series encoders
    Supports multiple fusion strategies
    """
    def __init__(self, config, encoder_configs):
        super().__init__()
        self.config = config
        self.encoder_names = config.get('encoders', ['TimeXer', 'iTransformer', 'PatchTST', 'TimeFilter'])
        self.fusion_method = config.get('fusion_method', 'weighted_average')

        # Load encoders
        self.encoders = nn.ModuleList()
        self.encoder_dims = []

        for encoder_name in self.encoder_names:
            encoder, encoder_dim = self._load_encoder(encoder_name, encoder_configs)
            self.encoders.append(encoder)
            self.encoder_dims.append(encoder_dim)

        # Check that all encoders have the same output dimension
        if len(set(self.encoder_dims)) != 1:
            print(f"Warning: Encoders have different output dimensions: {self.encoder_dims}")
            print("Ensemble will use the first encoder's dimension as output dimension")

        self.output_dim = self.encoder_dims[0]

        # Create fusion module
        self.fusion = self._create_fusion_module()

    def _load_encoder(self, encoder_name, encoder_configs):
        """Load a single encoder"""
        print(f"  Loading {encoder_name}...")

        # Import encoder module
        module = importlib.import_module(f'encoders.{encoder_name}')
        EncoderClass = getattr(module, 'Model')

        # Get encoder config
        model_config = SimpleNamespace(**encoder_configs[f'{encoder_name}_model'])

        # Create encoder
        encoder = EncoderClass(model_config).float()

        # Get output dimension
        encoder_dim = model_config.d_model

        return encoder, encoder_dim

    def _create_fusion_module(self):
        """Create fusion module based on configuration"""
        if self.fusion_method == 'average':
            print(f"  Fusion method: Average")
            return AverageFusion()

        elif self.fusion_method == 'weighted_average':
            weights = self.config.get('weights', None)
            learnable = self.config.get('learnable_weights', False)
            print(f"  Fusion method: Weighted Average (learnable={learnable})")
            if weights:
                print(f"  Initial weights: {weights}")
            return WeightedAverageFusion(len(self.encoders), weights, learnable)

        elif self.fusion_method == 'attention':
            hidden_dim = self.config.get('attention_hidden_dim', 64)
            print(f"  Fusion method: Attention (hidden_dim={hidden_dim})")
            return AttentionFusion(self.output_dim, hidden_dim)

        elif self.fusion_method == 'stacking':
            hidden_dim = self.config.get('stacking_hidden_dim', 128)
            dropout = self.config.get('stacking_dropout', 0.3)
            print(f"  Fusion method: Stacking (hidden_dim={hidden_dim}, dropout={dropout})")
            return StackingFusion(len(self.encoders), self.output_dim, hidden_dim, dropout)

        else:
            raise ValueError(f"Unknown fusion method: {self.fusion_method}")

    def forward(self, x):
        """
        Forward pass through ensemble

        Args:
            x: Input tensor [B, T, C]

        Returns:
            Fused representation [B, D]
        """
        # Get outputs from all encoders
        encoder_outputs = []
        for encoder in self.encoders:
            output = encoder(x)  # [B, D]
            encoder_outputs.append(output)

        # Fuse encoder outputs
        fused = self.fusion(encoder_outputs)

        return fused

    def get_encoder_outputs(self, x):
        """Get individual encoder outputs (for analysis)"""
        encoder_outputs = []
        with torch.no_grad():
            for i, encoder in enumerate(self.encoders):
                output = encoder(x)
                encoder_outputs.append({
                    'name': self.encoder_names[i],
                    'output': output
                })
        return encoder_outputs

    def get_fusion_weights(self):
        """Get fusion weights (if applicable)"""
        if isinstance(self.fusion, WeightedAverageFusion):
            weights = F.softmax(self.fusion.weights, dim=0)
            return {name: weight.item() for name, weight in zip(self.encoder_names, weights)}
        else:
            return None


def create_ensemble(config_path='configs/config.yaml'):
    """
    Create ensemble model from configuration file

    Args:
        config_path: Path to configuration YAML file

    Returns:
        EncoderEnsemble model
    """
    import yaml

    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Check if ensemble is enabled
    ensemble_config = config.get('ensemble', {})
    if not ensemble_config.get('enabled', False):
        raise ValueError("Ensemble mode is not enabled in config.yaml. Set ensemble.enabled to True.")

    print("=" * 60)
    print("Creating Encoder Ensemble")
    print("=" * 60)
    print(f"Encoders: {ensemble_config['encoders']}")
    print(f"Fusion method: {ensemble_config['fusion_method']}")
    print()

    # Create ensemble
    ensemble = EncoderEnsemble(ensemble_config, config)

    print()
    print(f"✓ Ensemble created successfully")
    print(f"  Number of encoders: {len(ensemble.encoders)}")
    print(f"  Output dimension: {ensemble.output_dim}")
    print("=" * 60)

    return ensemble
