import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# 1. НОВЫЙ ТОКЕНИЗАТОР ЦЕЛЬНЫХ КРИВЫХ БЕЗЬЕ -> SVG + ТАЙМЛАПС
# ============================================================================

class BezierStrokeTokenizer:
    """
    1 токен = 1 цельная кубическая кривая Безье:
      [x0, y0, x1, y1, dc1x, dc1y, dc2x, dc2y, width, alpha]
    """

    @staticmethod
    def decode_control_points(strokes: torch.Tensor) -> tuple[torch.Tensor, ...]:
        p0 = strokes[..., 0:2]
        p1 = strokes[..., 2:4]
        dc1 = strokes[..., 4:6]
        dc2 = strokes[..., 6:8]
        w = strokes[..., 8:9]
        alpha = strokes[..., 9:10]

        c1 = (2.0 / 3.0) * p0 + (1.0 / 3.0) * p1 + dc1
        c2 = (1.0 / 3.0) * p0 + (2.0 / 3.0) * p1 + dc2
        return p0, c1, c2, p1, w, alpha

    @staticmethod
    def strokes_to_svg(
        strokes: torch.Tensor,
        canvas_size: int = 384,
        alpha_thresh: float = 0.20,
        stroke_color: str = "#16161A",
        animate: bool = False,
        step_sec: float = 0.08,
    ) -> str:
        """strokes: (N, 10)"""
        if strokes.dim() == 3:
            strokes = strokes[0]

        p0, c1, c2, p1, w, alpha = BezierStrokeTokenizer.decode_control_points(strokes.detach().cpu())
        half = canvas_size / 2.0

        def to_px(pt):
            return half + pt[0].item() * half, half + pt[1].item() * half

        paths = []
        draw_idx = 0
        for i in range(strokes.size(0)):
            a = alpha[i, 0].item()
            if a < alpha_thresh:
                continue

            x0, y0 = to_px(p0[i])
            cx1, cy1 = to_px(c1[i])
            cx2, cy2 = to_px(c2[i])
            x1, y1 = to_px(p1[i])
            sw = max(0.8, w[i, 0].item() * half * 1.4)
            op = min(1.0, max(0.15, a))

            d = f"M {x0:.2f} {y0:.2f} C {cx1:.2f} {cy1:.2f}, {cx2:.2f} {cy2:.2f}, {x1:.2f} {y1:.2f}"
            if animate:
                begin = draw_idx * step_sec
                paths.append(
                    f'<path d="{d}" fill="none" stroke="{stroke_color}" stroke-opacity="{op:.2f}" '
                    f'stroke-width="{sw:.2f}" stroke-linecap="round" '
                    f'pathLength="1" stroke-dasharray="1" stroke-dashoffset="1">'
                    f'<animate attributeName="stroke-dashoffset" from="1" to="0" '
                    f'begin="{begin:.2f}s" dur="{step_sec * 1.5:.2f}s" fill="freeze"/>'
                    f'</path>'
                )
            else:
                paths.append(
                    f'<path d="{d}" fill="none" stroke="{stroke_color}" stroke-opacity="{op:.2f}" '
                    f'stroke-width="{sw:.2f}" stroke-linecap="round"/>'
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


# ============================================================================
# 2. ДИФФЕРЕНЦИРУЕМЫЙ РЕНДЕРЕР БЕЗЬЕ НА ЧИСТОМ PYTORCH GPU
# ============================================================================

class DiffBezierRenderer(nn.Module):
    """
    Превращает векторные кривые Безье (B, N, 10) в картинку (B, 1, H, W)
    полностью дифференцируемо — градиенты идут прямо в контрольные точки кривых!
    """
    def __init__(self, img_size: int = 96, num_segments: int = 12):
        super().__init__()
        self.img_size = img_size
        self.num_segments = num_segments

        coords = torch.linspace(-1.0, 1.0, img_size)
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        grid = torch.stack([gx, gy], dim=-1).reshape(1, 1, 1, img_size * img_size, 2)
        self.register_buffer("grid", grid)  # (1, 1, 1, P, 2)

        t = torch.linspace(0.0, 1.0, num_segments + 1).view(1, 1, num_segments + 1, 1)
        self.register_buffer("t", t)

    def forward(self, strokes: torch.Tensor, milestones: tuple[int, ...] = (16, 32, 48)) -> dict[int, torch.Tensor]:
        B, N, _ = strokes.shape
        P = self.img_size * self.img_size
        p0, c1, c2, p1, w, alpha = BezierStrokeTokenizer.decode_control_points(strokes)

        t = self.t
        omt = 1.0 - t
        # Точки вдоль кубической кривой Безье: (B, N, S+1, 2)
        pts = (
            (omt ** 3) * p0.unsqueeze(2)
            + 3.0 * (omt ** 2) * t * c1.unsqueeze(2)
            + 3.0 * omt * (t ** 2) * c2.unsqueeze(2)
            + (t ** 3) * p1.unsqueeze(2)
        )
        A = pts[:, :, :-1, :].unsqueeze(3)                      # (B, N, S, 1, 2)
        AB = (pts[:, :, 1:, :] - pts[:, :, :-1, :]).unsqueeze(3) # (B, N, S, 1, 2)
        ab_sq = (AB * AB).sum(-1, keepdim=True) + 1e-6

        log_trans = torch.zeros((B, P), device=strokes.device, dtype=strokes.dtype)
        outputs = {}

        # Считаем чанками по 8 штрихов, чтобы экономить видеопамять
        chunk = 8
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            AP = self.grid - A[:, s:e]
            u = ((AP * AB[:, s:e]).sum(-1, keepdim=True) / ab_sq[:, s:e]).clamp(0.0, 1.0)
            diff = AP - u * AB[:, s:e]
            dist_sq = (diff * diff).sum(-1).min(dim=2).values  # (B, C, P)

            w_c = w[:, s:e]  # (B, C, 1)
            a_c = alpha[:, s:e]
            ink = a_c * torch.exp(-dist_sq / (2.0 * (w_c ** 2) + 1e-6))
            log_trans = log_trans + torch.log((1.0 - ink.clamp(0.0, 0.98)).clamp(min=1e-4)).sum(dim=1)

            for m in milestones:
                if s < m <= e:
                    # Если рубеж внутри чанка — для простоты снимаем на конце чанка, когда кратно 8
                    outputs[m] = (1.0 - torch.exp(log_trans)).view(B, 1, self.img_size, self.img_size)

        if N not in outputs:
            outputs[N] = (1.0 - torch.exp(log_trans)).view(B, 1, self.img_size, self.img_size)
        return outputs


# ============================================================================
# 3. ХУДОЖНИК: VISION ENCODER + CAUSAL STROKE TRANSFORMER
# ============================================================================

class ResConvBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.GELU(),
            nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
        )
        self.skip = (
            nn.Sequential(nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False), nn.BatchNorm2d(out_c))
            if (stride != 1 or in_c != out_c)
            else nn.Identity()
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x) + self.skip(x))


def gaussian_blur_2d(img: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.1:
        return img
    k = int(2 * round(2.5 * sigma) + 1)
    x = torch.arange(k, device=img.device, dtype=img.dtype) - k // 2
    g1d = torch.exp(-(x ** 2) / (2.0 * sigma ** 2))
    g1d = g1d / g1d.sum()
    kernel = (g1d[:, None] * g1d[None, :]).view(1, 1, k, k)
    return F.conv2d(img, kernel, padding=k // 2)


class NeuralVectorPainter(nn.Module):
    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 6,
        num_strokes: int = 48,
        img_size: int = 96,
    ):
        super().__init__()
        self.num_strokes = num_strokes

        # 96x96 -> 48 -> 24 -> 12 -> 6x6 (36 пространственных токенов)
        self.vision_enc = nn.Sequential(
            ResConvBlock(1, 64, stride=2),
            ResConvBlock(64, 128, stride=2),
            ResConvBlock(128, d_model, stride=2),
            ResConvBlock(d_model, d_model, stride=2),
        )
        self.vis_pos_emb = nn.Parameter(torch.randn(1, 36, d_model) * 0.02)

        # Обучаемые упорядоченные слоты штрихов (сначала каркас, потом детали)
        self.stroke_queries = nn.Parameter(torch.randn(1, num_strokes, d_model) * 0.2)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

        self.stroke_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 10),
        )
        self.renderer = DiffBezierRenderer(img_size=img_size, num_segments=12)

    def predict_strokes(self, target_img: torch.Tensor) -> torch.Tensor:
        B = target_img.size(0)
        vis = self.vision_enc(target_img).flatten(2).transpose(1, 2) + self.vis_pos_emb  # (B, 36, D)

        queries = self.stroke_queries.expand(B, -1, -1)
        # Причинная маска: каждый следующий штрих видит план всех предыдущих!
        causal_mask = torch.triu(
            torch.ones(self.num_strokes, self.num_strokes, device=target_img.device, dtype=torch.bool),
            diagonal=1,
        )
        h = self.norm(self.decoder(tgt=queries, memory=vis, tgt_mask=causal_mask))
        raw = self.stroke_head(h)  # (B, N, 10)

        p0 = torch.tanh(raw[..., 0:2]) * 0.94
        p1 = torch.tanh(raw[..., 2:4]) * 0.94
        dc1 = torch.tanh(raw[..., 4:6]) * 0.45
        dc2 = torch.tanh(raw[..., 6:8]) * 0.45
        w = 0.015 + 0.028 * torch.sigmoid(raw[..., 8:9])
        alpha = torch.sigmoid(raw[..., 9:10])
        return torch.cat([p0, p1, dc1, dc2, w, alpha], dim=-1)

    def compute_loss(self, target_img: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        strokes = self.predict_strokes(target_img)
        renders = self.renderer(strokes, milestones=(16, 32, 48))

        # Прогрессивная пирамида размытия (сначала крупный каркас, потом резкие детали)
        loss_coarse = F.l1_loss(gaussian_blur_2d(renders[16], 4.0), gaussian_blur_2d(target_img, 4.0))
        loss_mid = F.l1_loss(gaussian_blur_2d(renders[32], 1.8), gaussian_blur_2d(target_img, 1.8))

        pred_fine = renders[48]
        # Усиленный вес на чёрные линии, чтобы тонкие детали не пропадали на белом фоне
        px_weight = 1.0 + 3.0 * target_img
        loss_fine = (torch.abs(pred_fine - target_img) * px_weight).mean()
        loss_blur_fine = F.l1_loss(gaussian_blur_2d(pred_fine, 0.9), gaussian_blur_2d(target_img, 0.9))

        # Регуляризация плавности кривых (чтобы не крутились узлами) и экономности туши
        dc_reg = (strokes[..., 4:8] ** 2).mean()
        alpha_reg = strokes[..., 9].mean()

        # Защита от вырожденных микроточек: поощряем штрихи иметь осмысленную длину
        chord = torch.norm(strokes[..., 2:4] - strokes[..., 0:2], dim=-1)
        short_pen = F.relu(0.06 - chord).mean()

        total = (
            1.5 * loss_coarse
            + 1.5 * loss_mid
            + 2.5 * loss_fine
            + 1.5 * loss_blur_fine
            + 0.08 * dc_reg
            + 0.02 * alpha_reg
            + 0.15 * short_pen
        )
        return total, {
            "loss": total.item(),
            "fine": loss_fine.item(),
            "coarse": loss_coarse.item(),
        }