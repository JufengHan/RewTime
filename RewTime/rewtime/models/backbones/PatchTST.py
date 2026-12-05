import torch
from torch import nn
from rewtime.models.layers.transformer import Encoder, EncoderLayer
from rewtime.models.layers.attention import FullAttention, AttentionLayer
from rewtime.models.layers.embedding import PatchEmbedding


class Transpose(nn.Module):
    def __init__(self, *dims, contiguous=False):
        super().__init__()
        self.dims, self.contiguous = dims, contiguous

    def forward(self, x):
        if self.contiguous:
            return x.transpose(*self.dims).contiguous()
        else:
            return x.transpose(*self.dims)


class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  # x: [bs x nvars x d_model x patch_num]
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x


class Model(nn.Module):
    """
    PatchTST with configurable patch length and optional explicit stride.

    Two behaviors are supported:

    1) Original PatchTST behavior
       If configs.patchtst_stride is None:
           stride  = patch_len // 2
           padding = stride
       This preserves the previous 50%-overlap implementation.

       Example:
           seq_len=720, patch_len=120
           -> stride=60, padding=60

    2) JointK-aligned behavior
       If configs.patchtst_stride is explicitly provided:
           stride  = configs.patchtst_stride
           padding = 0

       For JointK, use:
           patch_len       = K
           patchtst_stride = K

       Then one PatchTST patch corresponds exactly to one complete
       JointK latent block:

           [z_{1,1}, ..., z_{1,K}]
           [z_{2,1}, ..., z_{2,K}]
           ...

       Example:
           raw seq_len = 720
           JointK P=8, K=3
           latent seq_len = 720 / 8 * 3 = 270

           PatchTST:
               patch_len = 3
               stride    = 3
               padding   = 0
               patch_num = 90
    """

    def __init__(self, configs):
        super().__init__()

        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len

        # ============================================================
        # Patch length
        # ============================================================
        self.patch_len = int(configs.patch_len)

        if self.patch_len < 1:
            raise ValueError(
                f"PatchTST patch_len must be >= 1, got {self.patch_len}"
            )

        if self.patch_len > self.seq_len:
            raise ValueError(
                f"PatchTST patch_len={self.patch_len} cannot exceed "
                f"seq_len={self.seq_len}"
            )

        # ============================================================
        # Stride / padding
        #
        # Default:
        #   preserve the old PatchTST behavior:
        #       stride  = patch_len // 2
        #       padding = stride
        #
        # Explicit patchtst_stride:
        #   exact non-padded patching:
        #       stride  = patchtst_stride
        #       padding = 0
        #
        # For JointK-aligned PatchTST:
        #       patch_len       = K
        #       patchtst_stride = K
        # ============================================================
        requested_stride = getattr(configs, "patchtst_stride", None)

        if requested_stride is None:
            self.stride = max(1, self.patch_len // 2)
            self.padding = self.stride
            self.explicit_stride = False
        else:
            self.stride = int(requested_stride)

            if self.stride < 1:
                raise ValueError(
                    f"PatchTST patchtst_stride must be >= 1, "
                    f"got {self.stride}"
                )

            self.padding = 0
            self.explicit_stride = True

        # ============================================================
        # Patch embedding
        # ============================================================
        self.patch_embedding = PatchEmbedding(
            configs.d_model,
            self.patch_len,
            self.stride,
            self.padding,
            configs.dropout
        )

        # ============================================================
        # Transformer encoder
        # ============================================================
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(
                            False,
                            configs.factor,
                            attention_dropout=configs.dropout,
                            output_attention=False
                        ),
                        configs.d_model,
                        configs.n_heads
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                )
                for _ in range(configs.e_layers)
            ],
            norm_layer=nn.Sequential(
                Transpose(1, 2),
                nn.BatchNorm1d(configs.d_model),
                Transpose(1, 2)
            )
        )

        # ============================================================
        # Number of patches
        #
        # General formula after right padding:
        #
        #   patch_num =
        #       floor((seq_len + padding - patch_len) / stride) + 1
        #
        # This reproduces the old implementation when:
        #   padding = stride
        #
        # and gives exact non-overlap JointK blocks when:
        #   patch_len = stride = K
        #   padding = 0
        # ============================================================
        self.patch_num = (
            (self.seq_len + self.padding - self.patch_len)
            // self.stride
            + 1
        )

        if self.patch_num <= 0:
            raise ValueError(
                f"Invalid PatchTST patch configuration: "
                f"seq_len={self.seq_len}, "
                f"patch_len={self.patch_len}, "
                f"stride={self.stride}, "
                f"padding={self.padding}, "
                f"patch_num={self.patch_num}"
            )

        self.head_nf = configs.d_model * self.patch_num

        # ============================================================
        # Heads
        # ============================================================
        self.head = FlattenHead(
            configs.enc_in,
            self.head_nf,
            configs.pred_len,
            head_dropout=configs.dropout
        )

        # ============================================================
        # Configuration log
        # ============================================================
        patch_mode = (
            "explicit/no-padding"
            if self.explicit_stride
            else "default/50%-overlap"
        )

        print(
            f"PatchTST config: "
            f"seq_len={self.seq_len}, "
            f"patch_len={self.patch_len}, "
            f"stride={self.stride}, "
            f"padding={self.padding}, "
            f"patch_num={self.patch_num}, "
            f"mode={patch_mode}"
        )

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means

        stdev = torch.sqrt(
            torch.var(
                x_enc,
                dim=1,
                keepdim=True,
                unbiased=False
            ) + 1e-5
        )
        x_enc = x_enc / stdev

        x_enc = x_enc.permute(0, 2, 1)

        enc_out, n_vars = self.patch_embedding(x_enc)

        enc_out, attns = self.encoder(enc_out)

        enc_out = torch.reshape(
            enc_out,
            (
                -1,
                n_vars,
                enc_out.shape[-2],
                enc_out.shape[-1]
            )
        )

        enc_out = enc_out.permute(0, 1, 3, 2)

        dec_out = self.head(enc_out)
        dec_out = dec_out.permute(0, 2, 1)

        dec_out = dec_out * (
            stdev[:, 0, :]
            .unsqueeze(1)
            .repeat(1, self.pred_len, 1)
        )

        dec_out = dec_out + (
            means[:, 0, :]
            .unsqueeze(1)
            .repeat(1, self.pred_len, 1)
        )

        return dec_out


    def forward(
        self,
        x_enc,
        x_mark_enc,
        x_dec,
        x_mark_dec,
        mask=None
    ):
        dec_out = self.forecast(
            x_enc,
            x_mark_enc,
            x_dec,
            x_mark_dec
        )
        return dec_out[:, -self.pred_len:, :]
