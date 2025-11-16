import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from mamba_ssm import Mamba

from encoders.utils.layers.Embed import DataEmbedding

class Model(nn.Module):

    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = getattr(configs, 'task_name', 'long_term_forecast')
        self.pred_len = getattr(configs, 'pred_len', 0)
        self.seq_len = configs.seq_len
        self.d_model = configs.d_model

        self.d_inner = configs.d_model * configs.expand
        self.dt_rank = math.ceil(configs.d_model / 16) # TODO implement "auto"

        self.embedding = DataEmbedding(configs.enc_in, configs.d_model, configs.embed, configs.freq, configs.dropout)

        self.mamba = Mamba(
            d_model = configs.d_model,
            d_state = configs.d_ff,
            d_conv = configs.d_conv,
            expand = configs.expand,
        )

        self.out_layer = nn.Linear(configs.d_model, configs.c_out, bias=False)

        # For encoder output compatibility
        self.act = nn.GELU()
        self.dropout_layer = nn.Dropout(configs.dropout)
        self.projection = nn.Linear(configs.d_model * configs.seq_len, configs.d_model)

    def forecast(self, x_enc, x_mark_enc):
        mean_enc = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - mean_enc
        std_enc = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
        x_enc = x_enc / std_enc

        x = self.embedding(x_enc, x_mark_enc)
        x = self.mamba(x)
        x_out = self.out_layer(x)

        x_out = x_out * std_enc + mean_enc
        return x_out

    def forward_encoder(self, x_enc):
        """
        Encoder-only forward pass compatible with run.py interface
        Args:
            x_enc: [B, T, C] input tensor
        Returns:
            [B, d_model] encoded representation
        """
        # Normalization
        mean_enc = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - mean_enc
        std_enc = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
        x_enc = x_enc / std_enc

        # Embedding (no time marks in run.py)
        x = self.embedding(x_enc, None)

        # Mamba encoding
        x = self.mamba(x)  # [B, T, d_model]

        # Flatten and project to d_model
        x = x.reshape(x.shape[0], -1)  # [B, T * d_model]
        x = self.act(x)
        x = self.dropout_layer(x)
        x = self.projection(x)  # [B, d_model]

        return x

    def forward_original(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        """Original forward method for forecasting tasks"""
        if self.task_name in ['short_term_forecast', 'long_term_forecast']:
            x_out = self.forecast(x_enc, x_mark_enc)
            return x_out[:, -self.pred_len:, :]
        # other tasks not implemented
        return None

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        """
        Unified forward method that handles both interfaces
        - If x_mark_enc is None: encoder mode (for run.py)
        - Otherwise: forecasting mode (original interface)
        """
        if x_mark_enc is None and x_dec is None and x_mark_dec is None:
            # Encoder mode for run.py
            return self.forward_encoder(x_enc)
        else:
            # Original forecasting mode
            return self.forward_original(x_enc, x_mark_enc, x_dec, x_mark_dec, mask)