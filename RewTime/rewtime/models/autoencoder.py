import torch
import torch.nn as nn
import torch.nn.functional as F


class RewTimeAutoencoder(nn.Module):
    """
    Patch-wise reweaving and reconstruction for both stages.

    Patch-level encoder:
        (B,P,C)
          -> point-wise variable MLP C -> d_ff -> D
          -> temporal Conv1d D -> D
          -> AdaptiveAvgPool1d P -> K
          -> (B,K,D)

    Patch-level decoder:
        (B,K,D)
          -> linear interpolation K -> P
          -> temporal Conv1d D -> D
          -> point-wise variable MLP D -> d_ff -> C
          -> (B,P,C)

    AE pretraining:
        one dataset sample is exactly one P-length patch:

            (B,P,C) -> (B,K,D) -> (B,P,C)

        To reproduce the original RewTime training organization, use:
            seq_len = P
            dataset step = 1

        Therefore consecutive dataset samples are:
            [0:P], [1:P+1], [2:P+2], ...

    Forecasting:
        encode_sequence()/decode_sequence() keep the existing non-overlapping
        full-sequence patch organization so the backbone temporal mapping remains:
            L -> (L / P) * K

    P: patch length
    C: original variable dimension
    K: number of ordered latent temporal states
    D: latent feature dimension
    """

    def __init__(self, args):
        super().__init__()

        # ----------------------------------------------------
        # Basic configuration
        # ----------------------------------------------------
        # RewTime uses its own dedicated patch parameter.
        # --patch_len remains reserved for patch-based forecasting backbones.
        self.patch_len = getattr(args, "ae_patch_len", None)
        if self.patch_len is None:
            raise ValueError(
                "Set ae_patch_len independently of the forecasting backbone patch length."
            )
        self.patch_len = int(self.patch_len)

        self.enc_in = args.enc_in
        self.d_model = args.d_model
        self.d_ff = args.d_ff
        self.latent_k = args.latent_k

        if self.patch_len < 2:
            raise ValueError("ae_patch_len must be >= 2")

        if self.latent_k < 1:
            raise ValueError("latent_k must be >= 1")

        if self.latent_k > self.patch_len:
            raise ValueError(
                f"latent_k ({self.latent_k}) should not be larger "
                f"than patch_len ({self.patch_len})"
            )

        # ====================================================
        # Variable mixing
        # C -> d_ff -> D
        # Applied independently at every temporal position.
        #
        # (B,P,C) -> (B,P,D)
        # ====================================================
        self.variable_encoder = nn.Sequential(
            nn.Linear(self.enc_in, self.d_ff),
            nn.GELU(),
            nn.Linear(self.d_ff, self.d_model),
            nn.GELU(),
        )

        # ====================================================
        # Temporal mixing
        # (B,D,P) -> (B,D,P)
        #
        # Two ordinary Conv1d layers:
        #   k=3, dilation=1
        #   k=3, dilation=2
        # Effective receptive field = 7 positions.
        # ====================================================
        self.temporal_encoder = nn.Sequential(
            nn.Conv1d(
                self.d_model,
                self.d_model,
                kernel_size=3,
                padding=1,
                dilation=1,
            ),
            nn.GELU(),
            nn.Conv1d(
                self.d_model,
                self.d_model,
                kernel_size=3,
                padding=2,
                dilation=2,
            ),
            nn.GELU(),
        )

        # ====================================================
        # Shared ordered temporal compression
        # P -> K
        # ====================================================
        self.temporal_pool = nn.AdaptiveAvgPool1d(self.latent_k)

        # ====================================================
        # Decoder temporal refinement
        # ====================================================
        self.temporal_decoder = nn.Sequential(
            nn.Conv1d(
                self.d_model,
                self.d_model,
                kernel_size=3,
                padding=1,
            ),
            nn.GELU(),
            nn.Conv1d(
                self.d_model,
                self.d_model,
                kernel_size=3,
                padding=1,
            ),
            nn.GELU(),
        )

        # ====================================================
        # Variable reconstruction
        # D -> d_ff -> C
        # ====================================================
        self.variable_decoder = nn.Sequential(
            nn.Linear(self.d_model, self.d_ff),
            nn.GELU(),
            nn.Linear(self.d_ff, self.enc_in),
        )


    # ========================================================
    # Patch-level encoder
    # ========================================================
    def encode(self, x):
        """
        x:
            (B, P, C)

        return:
            (B, K, D)
        """
        if x.ndim != 3:
            raise ValueError(
                f"RewTime encode expects a 3-D tensor (B,P,C), got {x.shape}"
            )

        B, T, C = x.shape

        if T != self.patch_len:
            raise ValueError(
                f"Expected patch length {self.patch_len}, got {T}"
            )

        if C != self.enc_in:
            raise ValueError(
                f"Expected {self.enc_in} variables, got {C}"
            )

        # ----------------------------------------------------
        # 1. Point-wise variable mixing
        # (B,P,C) -> (B,P,D)
        # ----------------------------------------------------
        h = self.variable_encoder(x)

        # ----------------------------------------------------
        # 2. Temporal mixing
        # (B,P,D) -> (B,D,P)
        # ----------------------------------------------------
        h = h.transpose(1, 2)

        # Residual temporal encoding
        h = h + self.temporal_encoder(h)

        # ----------------------------------------------------
        # 3. Ordered temporal compression
        # (B,D,P) -> (B,D,K)
        # ----------------------------------------------------
        z = self.temporal_pool(h)

        # (B,D,K) -> (B,K,D)
        z = z.transpose(1, 2)

        return z

    # ========================================================
    # Patch-level decoder
    # ========================================================
    def decode(self, z):
        """
        z:
            (B, K, D)

        return:
            (B, P, C)
        """
        if z.ndim != 3:
            raise ValueError(
                f"RewTime decode expects a 3-D tensor (B,K,D), got {z.shape}"
            )

        B, latent_len, D = z.shape

        if latent_len != self.latent_k:
            raise ValueError(
                f"Expected latent length {self.latent_k}, got {latent_len}"
            )

        if D != self.d_model:
            raise ValueError(
                f"Expected latent dim {self.d_model}, got {D}"
            )

        # (B,K,D) -> (B,D,K)
        h = z.transpose(1, 2)

        # K -> P
        h = F.interpolate(
            h,
            size=self.patch_len,
            mode="linear",
            align_corners=False,
        )

        # Residual temporal refinement
        h = h + self.temporal_decoder(h)

        # (B,D,P) -> (B,P,D)
        h = h.transpose(1, 2)

        # D -> C
        x_hat = self.variable_decoder(h)

        return x_hat

    def forward(self, x):
        return self.decode(self.encode(x))

    # ========================================================
    # Full-sequence methods used by forecasting
    # ========================================================
    def encode_sequence(self, x):
        """
        Forecasting-time full-sequence encoder.

        Input:
            (B, L, C)

        Forecasting intentionally uses NON-OVERLAPPING P-length patches,
        preserving the existing temporal mapping:

            (B, L, C) -> (B, (L/P)*K, D)

        AE pretraining itself operates directly on one P-length dataset
        sample at a time; there is no extra patch extraction inside the AE.
        """
        if x.ndim != 3:
            raise ValueError(
                f"encode_sequence expects (B,L,C), got {x.shape}"
            )

        B, L, C = x.shape

        if C != self.enc_in:
            raise ValueError(
                f"Expected {self.enc_in} variables, got {C}"
            )

        if L % self.patch_len != 0:
            raise ValueError(
                f"Sequence length {L} must be divisible by "
                f"patch_len {self.patch_len}"
            )

        num_patches = L // self.patch_len

        # (B,L,C) -> (B,N,P,C)
        patches = x.reshape(
            B,
            num_patches,
            self.patch_len,
            C,
        )

        # (B,N,P,C) -> (B*N,P,C)
        patches = patches.reshape(
            B * num_patches,
            self.patch_len,
            C,
        )

        # (B*N,P,C) -> (B*N,K,D)
        z = self.encode(patches)

        # (B*N,K,D) -> (B,N,K,D)
        z = z.reshape(
            B,
            num_patches,
            self.latent_k,
            self.d_model,
        )

        # (B,N,K,D) -> (B,N*K,D)
        z = z.reshape(
            B,
            num_patches * self.latent_k,
            self.d_model,
        )

        return z

    def decode_sequence(self, z):
        """
        Forecasting-time full-sequence decoder.

        Latent:
            (B, N*K, D)

        Output:
            (B, N*P, C)

        This is the inverse of the non-overlapping forecasting-time
        encode_sequence() organization.
        """
        if z.ndim != 3:
            raise ValueError(
                f"decode_sequence expects (B,N*K,D), got {z.shape}"
            )

        B, latent_len, D = z.shape

        if D != self.d_model:
            raise ValueError(
                f"Expected latent dim {self.d_model}, got {D}"
            )

        if latent_len % self.latent_k != 0:
            raise ValueError(
                f"Latent length {latent_len} must be divisible by "
                f"K={self.latent_k}"
            )

        num_patches = latent_len // self.latent_k

        # (B,N*K,D) -> (B,N,K,D)
        z = z.reshape(
            B,
            num_patches,
            self.latent_k,
            D,
        )

        # (B,N,K,D) -> (B*N,K,D)
        z = z.reshape(
            B * num_patches,
            self.latent_k,
            D,
        )

        # (B*N,K,D) -> (B*N,P,C)
        patches = self.decode(z)

        # (B*N,P,C) -> (B,N,P,C)
        patches = patches.reshape(
            B,
            num_patches,
            self.patch_len,
            self.enc_in,
        )

        # (B,N,P,C) -> (B,N*P,C)
        x_hat = patches.reshape(
            B,
            num_patches * self.patch_len,
            self.enc_in,
        )

        return x_hat

    def extra_repr(self):
        return (
            f"P={self.patch_len}, K={self.latent_k}, "
            f"C={self.enc_in}, D={self.d_model}, ff={self.d_ff}"
        )
