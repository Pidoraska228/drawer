import math
import torch
import torch.nn as nn
import torch.nn.functional as F

CMD_PAD = 0
CMD_SOS = 1
CMD_MOVE = 2
CMD_LINE = 3
CMD_BEZIER = 4
CMD_EOS = 5
NUM_CMDS = 6


class VectorStrokeTokenizer:
    @staticmethod
    def encode_strokes(strokes: list[dict], max_len: int = 260) -> tuple[torch.Tensor, torch.Tensor]:
        cmd_map = {"move": CMD_MOVE, "line": CMD_LINE, "bezier": CMD_BEZIER}
        cmds = [CMD_SOS]
        cont = [[0.0] * 7]

        for s in strokes[: max_len - 2]:
            cmds.append(cmd_map[s["cmd"]])
            cont.append([
                float(s.get("dx", 0.0)),
                float(s.get("dy", 0.0)),
                float(s.get("c1x", 0.0)),
                float(s.get("c1y", 0.0)),
                float(s.get("c2x", 0.0)),
                float(s.get("c2y", 0.0)),
                float(s.get("w", 0.35)),
            ])

        cmds.append(CMD_EOS)
        cont.append([0.0] * 7)
        return torch.tensor(cmds, dtype=torch.long), torch.tensor(cont, dtype=torch.float32)

    @staticmethod
    def tokens_to_svg(
        cmds: torch.Tensor,
        cont: torch.Tensor,
        canvas_size: int = 384,
        max_stroke_width: float = 2.8,
        stroke_color: str = "#16161A",
        animate: bool = False,
        step_sec: float = 0.04,
    ) -> str:
        cmds_list = cmds.detach().cpu().tolist()
        cont_list = cont.detach().cpu().tolist()

        cx, cy = canvas_size / 2.0, canvas_size / 2.0
        scale = canvas_size * 0.44

        paths = []
        draw_idx = 0
        for cmd, params in zip(cmds_list, cont_list):
            if cmd in (CMD_PAD, CMD_SOS):
                continue
            if cmd == CMD_EOS:
                break

            dx, dy, c1x, c1y, c2x, c2y, w = params
            nx = cx + dx * scale
            ny = cy + dy * scale
            sw = max(0.7, min(1.0, w) * max_stroke_width)

            d = None
            if cmd == CMD_MOVE:
                cx, cy = nx, ny
            elif cmd == CMD_LINE:
                d = f"M {cx:.2f} {cy:.2f} L {nx:.2f} {ny:.2f}"
                cx, cy = nx, ny
            elif cmd == CMD_BEZIER:
                x1, y1 = cx + c1x * scale, cy + c1y * scale
                x2, y2 = cx + c2x * scale, cy + c2y * scale
                d = f"M {cx:.2f} {cy:.2f} C {x1:.2f} {y1:.2f}, {x2:.2f} {y2:.2f}, {nx:.2f} {ny:.2f}"
                cx, cy = nx, ny

            if d is not None:
                if animate:
                    begin = draw_idx * step_sec
                    paths.append(
                        f'<path d="{d}" fill="none" stroke="{stroke_color}" '
                        f'stroke-width="{sw:.2f}" stroke-linecap="round" stroke-linejoin="round" '
                        f'pathLength="1" stroke-dasharray="1" stroke-dashoffset="1">'
                        f'<animate attributeName="stroke-dashoffset" from="1" to="0" '
                        f'begin="{begin:.2f}s" dur="{step_sec * 1.4:.2f}s" fill="freeze"/>'
                        f'</path>'
                    )
                else:
                    paths.append(
                        f'<path d="{d}" fill="none" stroke="{stroke_color}" '
                        f'stroke-width="{sw:.2f}" stroke-linecap="round" stroke-linejoin="round"/>'
                    )
                draw_idx += 1

        body = "\n  ".join(paths)
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'viewBox="0 0 {canvas_size} {canvas_size}" width="{canvas_size}" height="{canvas_size}">\n'
            f'  <rect width="100%" height="100%" fill="#FAF8F5"/>\n'
            f'  {body}\n'
            f'</svg>'
        )


class FourierCoordEmbedding(nn.Module):
    def __init__(self, in_dim: int = 9, num_freqs: int = 8, out_dim: int = 256):
        super().__init__()
        freqs = 2.0 ** torch.arange(num_freqs, dtype=torch.float32) * math.pi
        self.register_buffer("freqs", freqs)
        feat_dim = in_dim * (1 + 2 * num_freqs)
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        angles = x.unsqueeze(-1) * self.freqs
        enc = torch.cat([x, torch.sin(angles).flatten(-2), torch.cos(angles).flatten(-2)], dim=-1)
        return self.proj(enc)


class LatentFiLM(nn.Module):
    def __init__(self, z_dim: int, d_model: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model * 2),
        )

    def forward(self, h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.net(z).unsqueeze(1).chunk(2, dim=-1)
        return h * (1.0 + gamma) + beta


class MDN2DHead(nn.Module):
    def __init__(self, in_dim: int, num_mixtures: int = 24):
        super().__init__()
        self.M = num_mixtures
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, num_mixtures * 6),
        )

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, ...]:
        raw = self.net(h)
        pi_logits, mu_x, mu_y, log_sx, log_sy, raw_rho = torch.split(raw, self.M, dim=-1)
        log_pi = F.log_softmax(pi_logits, dim=-1)
        sx = F.softplus(log_sx) + 1e-4
        sy = F.softplus(log_sy) + 1e-4
        rho = torch.tanh(raw_rho) * 0.95
        return log_pi, mu_x, mu_y, sx, sy, rho

    @staticmethod
    def nll_loss(params, target_dx, target_dy, mask) -> torch.Tensor:
        log_pi, mu_x, mu_y, sx, sy, rho = params
        x = target_dx.unsqueeze(-1)
        y = target_dy.unsqueeze(-1)
        nx = (x - mu_x) / sx
        ny = (y - mu_y) / sy
        one_minus_rho2 = 1.0 - rho ** 2
        z = nx ** 2 + ny ** 2 - 2.0 * rho * nx * ny
        log_norm = -math.log(2.0 * math.pi) - torch.log(sx) - torch.log(sy) - 0.5 * torch.log(one_minus_rho2)
        log_gauss = log_norm - z / (2.0 * one_minus_rho2)
        log_prob = torch.logsumexp(log_pi + log_gauss, dim=-1)
        nll = -log_prob * mask
        return nll.sum() / mask.sum().clamp(min=1.0)

    @staticmethod
    def sample(params, temperature: float = 0.45) -> tuple[torch.Tensor, torch.Tensor]:
        log_pi, mu_x, mu_y, sx, sy, rho = [p[:, -1, :] for p in params]
        scaled_logits = log_pi / max(temperature, 1e-4)
        idx = torch.distributions.Categorical(logits=scaled_logits).sample()
        b_idx = torch.arange(idx.size(0), device=idx.device)
        mx, my = mu_x[b_idx, idx], mu_y[b_idx, idx]
        s_x = sx[b_idx, idx] * math.sqrt(temperature)
        s_y = sy[b_idx, idx] * math.sqrt(temperature)
        r = rho[b_idx, idx]
        z1, z2 = torch.randn_like(mx), torch.randn_like(my)
        dx = mx + s_x * z1
        dy = my + s_y * (r * z1 + torch.sqrt(1.0 - r ** 2) * z2)
        return dx, dy


class VectorArtistVAE(nn.Module):
    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        enc_layers: int = 4,
        dec_layers: int = 6,
        z_dim: int = 128,
        num_mem_tokens: int = 8,
        num_mixtures: int = 24,
        max_len: int = 260,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.z_dim = z_dim
        self.num_mem_tokens = num_mem_tokens
        self.max_len = max_len

        self.cmd_emb = nn.Embedding(NUM_CMDS, d_model, padding_idx=CMD_PAD)
        self.coord_emb = FourierCoordEmbedding(in_dim=9, num_freqs=8, out_dim=d_model)

        # --- 1. Двунаправленный Энкодер замысла рисунка ---
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.enc_pos_emb = nn.Parameter(torch.randn(1, max_len + 1, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=enc_layers, enable_nested_tensor=False)
        self.enc_norm = nn.LayerNorm(d_model)
        self.to_latent = nn.Linear(d_model, z_dim * 2)

        # --- 2. Проекция замысла z в 8 опорных токенов памяти + FiLM ---
        self.z_to_memory = nn.Sequential(
            nn.Linear(z_dim, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, num_mem_tokens * d_model),
        )
        self.z_film = LatentFiLM(z_dim, d_model)

        # --- 3. Авторегрессионный Декодер с Cross-Attention на план z ---
        self.dec_pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=dec_layers)
        self.dec_norm = nn.LayerNorm(d_model)

        # --- 4. Головы вывода (цепное правило) ---
        self.cmd_head = nn.Linear(d_model, NUM_CMDS)
        self.tgt_cmd_emb = nn.Embedding(NUM_CMDS, 64)
        self.mdn_head = MDN2DHead(d_model + 64, num_mixtures=num_mixtures)
        self.shape_head = nn.Sequential(
            nn.Linear(d_model + 64 + 2, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 5),
        )

        # Сбалансированные веса команд (без преждевременного обрыва)
        cmd_weights = torch.tensor([1.0, 1.0, 1.2, 1.0, 1.0, 1.5], dtype=torch.float32)
        self.register_buffer("cmd_weights", cmd_weights)

    def _embed_tokens(self, cmds: torch.Tensor, cont: torch.Tensor) -> torch.Tensor:
        abs_xy = torch.cumsum(cont[..., :2], dim=1).clamp(-1.5, 1.5)
        cont_with_abs = torch.cat([cont, abs_xy], dim=-1)
        return self.cmd_emb(cmds) + self.coord_emb(cont_with_abs)

    def encode_latent(self, cmds: torch.Tensor, cont: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T = cmds.shape
        x = self._embed_tokens(cmds, cont)
        cls = self.cls_token.expand(B, 1, -1)
        enc_in = torch.cat([cls, x], dim=1) + self.enc_pos_emb[:, : T + 1, :]

        pad_mask = torch.cat(
            [torch.zeros((B, 1), dtype=torch.bool, device=cmds.device), cmds == CMD_PAD],
            dim=1,
        )
        h = self.enc_norm(self.encoder(enc_in, src_key_padding_mask=pad_mask))
        mu, logvar = self.to_latent(h[:, 0, :]).chunk(2, dim=-1)
        logvar = logvar.clamp(-10.0, 4.0)
        return mu, logvar

    def decode_sequence(self, cmds: torch.Tensor, cont: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        B, T = cmds.shape
        memory = self.z_to_memory(z).view(B, self.num_mem_tokens, self.d_model)
        x = self._embed_tokens(cmds, cont) + self.dec_pos_emb[:, :T, :]
        x = self.z_film(x, z)

        causal_mask = torch.triu(torch.ones(T, T, device=cmds.device, dtype=torch.bool), diagonal=1)
        pad_mask = cmds == CMD_PAD

        h = self.decoder(
            tgt=x,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=pad_mask,
        )
        return self.dec_norm(h)

    def compute_loss(
        self, cmds: torch.Tensor, cont: torch.Tensor, kl_weight: float = 0.05
    ) -> tuple[torch.Tensor, dict[str, float]]:
        # 1. Энкодим чистый рисунок целиком в замысел z
        mu, logvar = self.encode_latent(cmds, cont)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)

        # 2. Декодируем с лёгким шумом устойчивости на входе
        inp_cmds, tgt_cmds = cmds[:, :-1], cmds[:, 1:]
        inp_cont, tgt_cont = cont[:, :-1, :], cont[:, 1:, :]

        if self.training:
            valid_inp = ((inp_cmds != CMD_PAD) & (inp_cmds != CMD_SOS)).unsqueeze(-1).float()
            noise = torch.randn_like(inp_cont) * 0.010
            noise[..., 6] = 0.0
            noisy_inp_cont = inp_cont + noise * valid_inp
        else:
            noisy_inp_cont = inp_cont

        h = self.decode_sequence(inp_cmds, noisy_inp_cont, z)

        cmd_logits = self.cmd_head(h)
        loss_cmd = F.cross_entropy(
            cmd_logits.reshape(-1, NUM_CMDS),
            tgt_cmds.reshape(-1),
            weight=self.cmd_weights,
            ignore_index=CMD_PAD,
        )

        t_cmd_e = self.tgt_cmd_emb(tgt_cmds)
        mdn_params = self.mdn_head(torch.cat([h, t_cmd_e], dim=-1))
        move_mask = ((tgt_cmds == CMD_MOVE) | (tgt_cmds == CMD_LINE) | (tgt_cmds == CMD_BEZIER)).float()
        loss_mdn = MDN2DHead.nll_loss(mdn_params, tgt_cont[..., 0], tgt_cont[..., 1], move_mask)

        shape_in = torch.cat([h, t_cmd_e, tgt_cont[..., :2]], dim=-1)
        shape_out = self.shape_head(shape_in)
        pred_ctrl = shape_out[..., :4]
        pred_w = torch.sigmoid(shape_out[..., 4])

        bezier_mask = (tgt_cmds == CMD_BEZIER).float().unsqueeze(-1)
        if bezier_mask.sum() > 0:
            loss_ctrl = (
                F.smooth_l1_loss(pred_ctrl, tgt_cont[..., 2:6], reduction="none") * bezier_mask
            ).sum() / (bezier_mask.sum() * 4.0)
        else:
            loss_ctrl = torch.tensor(0.0, device=cmds.device)

        draw_mask = ((tgt_cmds == CMD_LINE) | (tgt_cmds == CMD_BEZIER)).float()
        if draw_mask.sum() > 0:
            loss_w = (F.smooth_l1_loss(pred_w, tgt_cont[..., 6], reduction="none") * draw_mask).sum() / draw_mask.sum()
        else:
            loss_w = torch.tensor(0.0, device=cmds.device)

        # Free-Bits KL-регуляризация: не даёт декодеру забыть про z
        kl_per_dim = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())
        loss_kl = torch.clamp(kl_per_dim.mean(dim=0), min=0.05).sum()

        total_loss = loss_cmd + 0.5 * loss_mdn + 2.0 * loss_ctrl + 1.0 * loss_w + kl_weight * loss_kl
        return total_loss, {
            "loss": total_loss.item(),
            "cmd": loss_cmd.item(),
            "mdn": loss_mdn.item(),
            "kl": loss_kl.item(),
        }

    @torch.no_grad()
    def generate(
        self,
        z: torch.Tensor | None = None,
        max_steps: int = 235,
        temperature: float = 0.45,
        z_scale: float = 0.8,
        device: str = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.eval()
        if z is None:
            z = torch.randn(1, self.z_dim, device=device) * z_scale

        cmds = torch.tensor([[CMD_SOS]], dtype=torch.long, device=device)
        cont = torch.zeros((1, 1, 7), dtype=torch.float32, device=device)

        for _ in range(max_steps):
            if cmds.size(1) >= self.max_len:
                break

            h = self.decode_sequence(cmds, cont, z)
            last_h = h[:, -1:, :]

            cmd_logits = self.cmd_head(last_h[:, 0, :]) / max(temperature, 1e-4)
            cmd_logits[:, CMD_PAD] = -1e9
            cmd_logits[:, CMD_SOS] = -1e9
            next_cmd = torch.distributions.Categorical(logits=cmd_logits).sample()
            cmd_val = next_cmd.item()

            if cmd_val == CMD_EOS:
                cmds = torch.cat([cmds, next_cmd.unsqueeze(1)], dim=1)
                cont = torch.cat([cont, torch.zeros((1, 1, 7), device=device)], dim=1)
                break

            t_cmd_e = self.tgt_cmd_emb(next_cmd).unsqueeze(1)
            mdn_params = self.mdn_head(torch.cat([last_h, t_cmd_e], dim=-1))
            dx, dy = MDN2DHead.sample(mdn_params, temperature=temperature)
            dx = dx.clamp(-1.5, 1.5)
            dy = dy.clamp(-1.5, 1.5)

            dxy = torch.stack([dx, dy], dim=-1).unsqueeze(1)
            shape_out = self.shape_head(torch.cat([last_h, t_cmd_e, dxy], dim=-1))[:, 0, :]

            if cmd_val == CMD_BEZIER:
                c1x, c1y, c2x, c2y = shape_out[:, 0], shape_out[:, 1], shape_out[:, 2], shape_out[:, 3]
                w = torch.sigmoid(shape_out[:, 4])
            elif cmd_val == CMD_LINE:
                c1x = c1y = c2x = c2y = torch.zeros_like(dx)
                w = torch.sigmoid(shape_out[:, 4])
            else:
                c1x = c1y = c2x = c2y = torch.zeros_like(dx)
                w = torch.full_like(dx, 0.3)

            next_cont = torch.stack([dx, dy, c1x, c1y, c2x, c2y, w], dim=-1).unsqueeze(1)
            cmds = torch.cat([cmds, next_cmd.unsqueeze(1)], dim=1)
            cont = torch.cat([cont, next_cont], dim=1)

        return cmds[0], cont[0]