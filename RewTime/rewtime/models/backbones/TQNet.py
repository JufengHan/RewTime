import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    """
    TQNet adapted to the existing Time-Series-Library-style backbone interface.

    Core TQNet computation is unchanged:
        x -> RevIN -> Temporal Query attention -> MLP -> forecast

    Compatibility additions:
      1) forward() accepts both:
           model(x, cycle_index)
         and the project's generic call:
           model(x, x_mark, x_dec, y_mark)

      2) tq_n_heads makes the original hard-coded attention head count
         configurable. This is necessary when JointK changes seq_len.
         Example: raw L=720, P=8, K=3 -> latent seq_len=270.
         270 is not divisible by 4, so tq_n_heads=2 is valid.

      3) For JointK latent forecasting on hourly ETT data, cycle_index is
         recovered from the pooled latent time marks. The original TQNet
         data loader explicitly returns cycle_index; the current project
         does not. This adapter reconstructs the same forecast-start phase
         from the time marks without changing the project's data loader.

    For ETTh1 / ETTh2:
        tq_raw_cycle = 24

    For JointK P=8, K=3:
        latent cycle = 24 * 3 / 8 = 9
    """

    def __init__(self, configs):
        super(Model, self).__init__()

        self.seq_len = int(configs.seq_len)
        self.pred_len = int(configs.pred_len)
        self.enc_in = int(configs.enc_in)
        self.cycle_len = int(configs.cycle)
        self.model_type = configs.model_type
        self.d_model = int(configs.d_model)
        self.dropout = float(configs.dropout)
        self.use_revin = int(configs.use_revin)

        # Integration-only configuration.
        self.tq_n_heads = int(getattr(configs, "tq_n_heads", 4))
        self.tq_raw_cycle = int(getattr(configs, "tq_raw_cycle", self.cycle_len))
        self.tq_time_feature_index = int(
            getattr(configs, "tq_time_feature_index", 0)
        )
        self.freq = str(getattr(configs, "freq", "h")).lower()

        self.ae_patch_len = getattr(configs, "ae_patch_len", None)
        self.latent_k = getattr(configs, "latent_k", None)

        if self.tq_n_heads < 1:
            raise ValueError(
                f"TQNet tq_n_heads must be >= 1, got {self.tq_n_heads}"
            )

        if self.seq_len % self.tq_n_heads != 0:
            raise ValueError(
                "TQNet channel attention requires seq_len divisible by "
                f"tq_n_heads, but got seq_len={self.seq_len}, "
                f"tq_n_heads={self.tq_n_heads}. "
                "For JointK P=8,K=3,L=720, latent seq_len=270, "
                "so use --tq_n_heads 2 (or 1)."
            )

        self.use_tq = True
        self.channel_aggre = True

        if self.use_tq:
            self.temporalQuery = torch.nn.Parameter(
                torch.zeros(self.cycle_len, self.enc_in),
                requires_grad=True
            )

        if self.channel_aggre:
            self.channelAggregator = nn.MultiheadAttention(
                embed_dim=self.seq_len,
                num_heads=self.tq_n_heads,
                batch_first=True,
                dropout=0.5
            )

        self.input_proj = nn.Linear(self.seq_len, self.d_model)

        self.model = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
        )

        self.output_proj = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(self.d_model, self.pred_len)
        )

        # Build templates used only when the project calls TQNet with
        # JointK-pooled hourly time marks instead of explicit cycle_index.
        self.register_buffer(
            "_jointk_phase_templates",
            self._build_jointk_phase_templates(),
            persistent=False
        )

        print(
            f"TQNet config: seq_len={self.seq_len}, "
            f"pred_len={self.pred_len}, enc_in={self.enc_in}, "
            f"d_model={self.d_model}, cycle={self.cycle_len}, "
            f"raw_cycle={self.tq_raw_cycle}, heads={self.tq_n_heads}, "
            f"use_revin={self.use_revin}"
        )

    def _build_jointk_phase_templates(self):
        """
        Build expected pooled HourOfDay time-feature templates for every
        possible raw-cycle patch start.

        This is used for ETTh-style hourly data with timeF encoding:
            HourOfDay = hour / 23 - 0.5

        The current JointK project pools each P-point time-mark patch to K
        ordered positions with adaptive_avg_pool1d. We reproduce exactly
        that operation and then match the last latent block at runtime.
        """
        if self.ae_patch_len is None or self.latent_k is None:
            return torch.empty(0)

        P = int(self.ae_patch_len)
        K = int(self.latent_k)

        if P <= 0 or K <= 0:
            return torch.empty(0)

        # This exact inversion is intended for hourly cycles such as
        # ETTh1 / ETTh2 with raw cycle 24.
        if self.tq_raw_cycle != 24:
            return torch.empty(0)

        templates = []

        for start in range(self.tq_raw_cycle):
            hours = (
                torch.arange(P, dtype=torch.float32) + float(start)
            ) % float(self.tq_raw_cycle)

            # Standard Time-Series-Library HourOfDay timeF scaling.
            hour_feature = hours / 23.0 - 0.5

            pooled = F.adaptive_avg_pool1d(
                hour_feature.view(1, 1, P),
                K
            ).view(K)

            templates.append(pooled)

        return torch.stack(templates, dim=0)

    @staticmethod
    def _decode_time_feature(feature, max_value):
        """
        Inverse of the standard Time-Series-Library timeF scaling:
            value / max_value - 0.5
        """
        return torch.round(
            (feature + 0.5) * float(max_value)
        ).long()

    def _cycle_index_from_raw_time_mark(self, x_mark):
        """
        Recover the forecast-start cycle index for PURE/original-space TQNet.

        Supported standard Time-Series-Library timeF layouts:

        Hourly (freq='h'):
            [HourOfDay, DayOfWeek, DayOfMonth, DayOfYear]

            cycle=24:
                daily phase

            cycle=168:
                weekly phase

        Minutely (freq='t' / 'min'):
            [MinuteOfHour, HourOfDay, DayOfWeek,
             DayOfMonth, DayOfYear]

            cycle=96:
                15-minute daily phase (ETTm1 / ETTm2)

            cycle=144:
                10-minute daily phase (Weather)

        Daily (freq='d'):
            [DayOfWeek, DayOfMonth, DayOfYear]

            cycle=7:
                weekly phase

        The official TQNet data loader returns cycle_index at s_end,
        i.e. the first forecast position. Since x_mark ends at s_end-1,
        we reconstruct the phase of the last input point and add 1.
        """
        freq = self.freq

        # ------------------------------------------------------
        # Hourly data
        # ------------------------------------------------------
        if freq in {"h", "1h", "hour", "hourly"}:
            hour = self._decode_time_feature(
                x_mark[:, -1, 0], 23
            )

            if self.tq_raw_cycle == 24:
                last_phase = hour

            elif self.tq_raw_cycle == 168:
                if x_mark.shape[-1] < 2:
                    raise ValueError(
                        "TQNet weekly hourly cycle requires DayOfWeek "
                        "in x_mark feature index 1."
                    )

                day_of_week = self._decode_time_feature(
                    x_mark[:, -1, 1], 6
                )
                last_phase = day_of_week * 24 + hour

            else:
                raise ValueError(
                    f"Unsupported hourly TQNet raw cycle "
                    f"{self.tq_raw_cycle}. Supported: 24, 168."
                )

        # ------------------------------------------------------
        # Minute-resolution data
        # ------------------------------------------------------
        elif freq in {"t", "min", "1min", "minute", "minutely"}:
            if x_mark.shape[-1] < 2:
                raise ValueError(
                    "TQNet minutely cycle requires MinuteOfHour and "
                    "HourOfDay in x_mark."
                )

            if self.tq_raw_cycle % 24 != 0:
                raise ValueError(
                    f"Minutely TQNet raw cycle {self.tq_raw_cycle} "
                    "must be divisible by 24."
                )

            slots_per_hour = self.tq_raw_cycle // 24

            minute = self._decode_time_feature(
                x_mark[:, -1, 0], 59
            )
            hour = self._decode_time_feature(
                x_mark[:, -1, 1], 23
            )

            # Examples:
            #   cycle=96  -> slots/hour=4 -> 15-minute slots
            #   cycle=144 -> slots/hour=6 -> 10-minute slots
            minute_slot = torch.round(
                minute.float()
                * float(slots_per_hour)
                / 60.0
            ).long()

            minute_slot = torch.clamp(
                minute_slot,
                min=0,
                max=slots_per_hour - 1
            )

            last_phase = hour * slots_per_hour + minute_slot

        # ------------------------------------------------------
        # Daily data
        # ------------------------------------------------------
        elif freq in {"d", "1d", "day", "daily"}:
            if self.tq_raw_cycle != 7:
                raise ValueError(
                    f"Daily TQNet currently supports cycle=7, got "
                    f"{self.tq_raw_cycle}."
                )

            day_of_week = self._decode_time_feature(
                x_mark[:, -1, 0], 6
            )
            last_phase = day_of_week

        else:
            raise ValueError(
                f"Unsupported TQNet freq='{self.freq}' for automatic "
                "cycle-index recovery."
            )

        raw_start = (
            last_phase + 1
        ) % self.tq_raw_cycle

        if self.cycle_len == self.tq_raw_cycle:
            return raw_start

        mapped = torch.floor(
            raw_start.float()
            * float(self.cycle_len)
            / float(self.tq_raw_cycle)
        ).long()

        return mapped % self.cycle_len

    def _cycle_index_from_jointk_time_mark(self, x_mark):
        """
        Recover the raw forecast-start phase from the last JointK latent
        time-mark block and map it to the latent TQ cycle.

        For each sample:
          1) take the last K pooled HourOfDay marks,
          2) match them to the precomputed P->K templates,
          3) recover the raw start phase of the final P-point block,
          4) raw forecast start = patch_start + P,
          5) map raw phase to latent-cycle phase.
        """
        if self._jointk_phase_templates.numel() == 0:
            raise ValueError(
                "Cannot infer TQNet cycle_index from JointK time marks. "
                "The automatic adapter currently supports hourly data "
                "with --tq_raw_cycle 24. For another dataset/cycle, "
                "provide the original TQNet cycle index through the "
                "training/data-loader path."
            )

        K = int(self.latent_k)
        P = int(self.ae_patch_len)

        if x_mark.shape[1] < K:
            raise ValueError(
                f"TQNet expected at least K={K} latent time marks, "
                f"got length={x_mark.shape[1]}"
            )

        observed = x_mark[
            :, -K:, self.tq_time_feature_index
        ].float()

        templates = self._jointk_phase_templates.to(
            device=observed.device,
            dtype=observed.dtype
        )

        # [B, raw_cycle, K]
        diff = (
            observed.unsqueeze(1)
            - templates.unsqueeze(0)
        )

        mse = torch.mean(diff * diff, dim=-1)
        last_patch_raw_start = torch.argmin(mse, dim=1).long()

        raw_forecast_start = (
            last_patch_raw_start + P
        ) % self.tq_raw_cycle

        mapped = torch.floor(
            raw_forecast_start.float()
            * float(self.cycle_len)
            / float(self.tq_raw_cycle)
        ).long()

        return mapped % self.cycle_len

    def _resolve_cycle_index(self, second_arg, x):
        """
        Support both official TQNet and the current project's generic model call.

        Official:
            model(x, cycle_index)
            cycle_index shape [B]

        Current project:
            model(x, x_mark, x_dec, y_mark)
            second_arg is x_mark shape [B, L, M]
        """
        if second_arg is None:
            raise ValueError(
                "TQNet requires either cycle_index or x_mark."
            )

        # Official TQNet path.
        if second_arg.ndim == 1:
            return second_arg.long().to(x.device)

        # Generic Time-Series-Library call: second_arg is x_mark.
        if second_arg.ndim != 3:
            raise ValueError(
                "TQNet expected cycle_index [B] or x_mark [B,L,M], "
                f"got shape={tuple(second_arg.shape)}"
            )

        x_mark = second_arg.to(x.device)

        # JointK latent path: current project has P->K pooled time marks.
        if (
            self.ae_patch_len is not None
            and self.latent_k is not None
            and self._jointk_phase_templates.numel() > 0
        ):
            return self._cycle_index_from_jointk_time_mark(x_mark)

        # Original raw hourly path.
        return self._cycle_index_from_raw_time_mark(x_mark)

    def forward(
        self,
        x,
        cycle_index_or_x_mark,
        x_dec=None,
        y_mark=None,
        *args,
        **kwargs
    ):
        cycle_index = self._resolve_cycle_index(
            cycle_index_or_x_mark,
            x
        )

        # instance norm
        if self.use_revin:
            seq_mean = torch.mean(x, dim=1, keepdim=True)
            seq_var = torch.var(x, dim=1, keepdim=True) + 1e-5
            x = (x - seq_mean) / torch.sqrt(seq_var)

        # b,s,c -> b,c,s
        x_input = x.permute(0, 2, 1)

        if self.use_tq:
            gather_index = (
                cycle_index.view(-1, 1)
                + torch.arange(
                    self.seq_len,
                    device=cycle_index.device
                ).view(1, -1)
            ) % self.cycle_len

            query_input = self.temporalQuery[
                gather_index
            ].permute(0, 2, 1)

            if self.channel_aggre:
                channel_information = self.channelAggregator(
                    query=query_input,
                    key=x_input,
                    value=x_input
                )[0]
            else:
                channel_information = query_input
        else:
            if self.channel_aggre:
                channel_information = self.channelAggregator(
                    query=x_input,
                    key=x_input,
                    value=x_input
                )[0]
            else:
                channel_information = 0

        input = self.input_proj(
            x_input + channel_information
        )

        hidden = self.model(input)

        output = self.output_proj(
            hidden + input
        ).permute(0, 2, 1)

        # instance denorm
        if self.use_revin:
            output = (
                output * torch.sqrt(seq_var) + seq_mean
            )

        return output
