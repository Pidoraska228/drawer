import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class BezierStrokeTokenizer:
    """
    1 токен = 1 цельная кубическая кривая Безье:
      [x0, y0, x1, y1, dc1x, dc1y, dc2x, dc2y, width]
    """

    @staticmethod
    def decode_control_points(strokes: torch.Tensor) -> tuple[torch.Tensor, ...]:
        p0 = strokes[..., 0:2]
        p1 = strokes[..., 2:4]
        dc1 = strokes[..., 4:6]
        dc2 = strokes[..., 6:8]
        w = strokes[..., 8:9]

        c1 = (2.0 / 3.0) * p0 + (1.0 / 3.0) * p1 + dc1
        c2 = (1.0 / 3.0) * p0 + (2.0 / 3.0) * p1 + dc2
        return p0, c1, c2, p1, w

    @staticmethod
    def strokes_to_svg(
        strokes: torch.Tensor,
        canvas_size: int = 384,
        stroke_color: str = "#16161A",
    ) -> str:
        if strokes.dim() == 3:
            strokes = strokes[0]

        p0, c1, c2, p1, w = BezierStrokeTokenizer.decode_control_points(strokes.detach().cpu())
        half = canvas_size / 2.0

        def to_px(pt):
            return half + pt[0].item() * half, half + pt[1].item() * half

        paths = []
        for i in range(strokes.size(0)):
            x0, y0 = to_px(p0[i])
            cx1, cy1 = to_px(c1[i])
            cx2, cy2 = to_px(c2[i])
            x1, y1 = to_px(p1[i])
            sw = max(0.7, w[i, 0].item() * half * 0.9)
            d = f"M {x0:.2f} {y0:.2f} C {cx1:.2f} {cy1:.2f}, {cx2:.2f} {cy2:.2f}, {x1:.2f} {y1:.2f}"
            paths.append(
                f'<path d="{d}" fill="none" stroke="{stroke_color}" '
                f'stroke-width="{sw:.2f}" stroke-linecap="round"/>'
            )

        body = "\n  ".join(paths)
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'viewBox="0 0 {canvas_size} {canvas_size}" width="{canvas_size}" height="{canvas_size}">\n'
            f'  <rect width="100%" height="100%" fill="#FAF8F5"/>\n'
            f'  {body}\n'
            f'</svg>'
        )


class DiffBezierRenderer(nn.Module):
    def __init__(self, img_size: int = 96, num_segments: int = 12):
        super().__init__()
        self.img_size = img_size
        coords = torch.linspace(-1.0, 1.0, img_size)
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        grid = torch.stack([gx, gy], dim=-1).reshape(1, 1, 1, img_size * img_size, 2)
        self.register_buffer("grid", grid)

        t = torch.linspace(0.0, 1.0, num_segments + 1).view(1, 1, num_segments + 1, 1)
        self.register_buffer("t", t)

    def forward(self, strokes: torch.Tensor) -> torch.Tensor:
        """Рендерит пачку из K штрихов (B, K, 9) -> (B, 1, H, W)."""
        B, K, _ = strokes.shape
        p0, c1, c2, p1, w = BezierStrokeTokenizer.decode_control_points(strokes)

        t = self.t
        omt = 1.0 - t
        pts = (
            (omt ** 3) * p0.unsqueeze(2)
            + 3.0 * (omt ** 2) * t * c1.unsqueeze(2)
            + 3.0 * omt * (t ** 2) * c2.unsqueeze(2)
            + (t ** 3) * p1.unsqueeze(2)
        )
        A = pts[:, :, :-1, :].unsqueeze(3)
        AB = (pts[:, :, 1:, :] - pts[:, :, :-1, :]).unsqueeze(3)
        ab_sq = (AB * AB).sum(-1, keepdim=True) + 1e-6

        AP = self.grid - A
        u = ((AP * AB).sum(-1, keepdim=True) / ab_sq).clamp(0.0, 1.0)
        diff = AP - u * AB
        dist_sq = (diff * diff).sum(-1).min(dim=2).values  # (B, K, P)

        ink = 0.85 * torch.exp(-dist_sq / (2.0 * (w ** 2) + 1e-6))
        log_trans = torch.log((1.0 - ink.clamp(0.0, 0.98)).clamp(min=1e-4)).sum(dim=1)
        return (1.0 - torch.exp(log_trans)).view(B, 1, self.img_size, self.img_size)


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


def soft_dice_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    inter = (pred * target).sum(dim=(1, 2, 3))
    denom = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()


class IterativeVectorPainter(nn.Module):
    """
    Итеративный художник: делает num_steps подходов по strokes_per_step кривых Безье.
    На каждом шаге смотрит на [Цель, Текущий холст, Что ещё не дорисовали].
    """
    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        num_steps: int = 8,
        strokes_per_step: int = 8,
        img_size: int = 96,
    ):
        super().__init__()
        self.num_steps = num_steps
        self.strokes_per_step = strokes_per_step

        # 96x96 -> 48 -> 24 -> 12x12 (144 пространственных токена для высокой точности!)
        self.vision_enc = nn.Sequential(
            ResConvBlock(3, 64, stride=2),
            ResConvBlock(64, 128, stride=2),
            ResConvBlock(128, d_model, stride=2),
            ResConvBlock(d_model, d_model, stride=1),
        )
        self.vis_pos_emb = nn.Parameter(torch.randn(1, 144, d_model) * 0.02)
        self.step_emb = nn.Embedding(num_steps, d_model)
        self.stroke_queries = nn.Parameter(torch.randn(1, strokes_per_step, d_model) * 0.35)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

        self.stroke_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 9),
        )
        self.renderer = DiffBezierRenderer(img_size=img_size, num_segments=12)

    def predict_step(self, target_img: torch.Tensor, canvas_prev: torch.Tensor, step_idx: int) -> torch.Tensor:
        B = target_img.size(0)
        residual = (target_img - canvas_prev).clamp(min=0.0)
        inp = torch.cat([target_img, canvas_prev, residual], dim=1)  # (B, 3, 96, 96)

        vis = self.vision_enc(inp).flatten(2).transpose(1, 2) + self.vis_pos_emb  # (B, 144, D)
        s_e = self.step_emb(torch.full((B,), step_idx, dtype=torch.long, device=target_img.device)).unsqueeze(1)
        queries = self.stroke_queries.expand(B, -1, -1) + s_e

        h = self.norm(self.decoder(tgt=queries, memory=vis))
        raw = self.stroke_head(h)  # (B, 8, 9)

        p0 = torch.tanh(raw[..., 0:2]) * 0.94
        p1 = torch.tanh(raw[..., 2:4]) * 0.94
        dc1 = torch.tanh(raw[..., 4:6]) * 0.45
        dc2 = torch.tanh(raw[..., 6:8]) * 0.45
        # Тонкий чистый манга-линер
        w = 0.008 + 0.011 * torch.sigmoid(raw[..., 8:9])
        return torch.cat([p0, p1, dc1, dc2, w], dim=-1)

    @torch.no_grad()
    def paint_full(self, target_img: torch.Tensor) -> torch.Tensor:
        self.eval()
        canvas = torch.zeros_like(target_img)
        all_strokes = []
        for k in range(self.num_steps):
            s_k = self.predict_step(target_img, canvas, k)
            ink_k = self.renderer(s_k)
            canvas = canvas + (1.0 - canvas) * ink_k
            all_strokes.append(s_k)
        return torch.cat(all_strokes, dim=1)  # (B, 64, 9)

    def compute_loss(self, target_img: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        canvas = torch.zeros_like(target_img)
        total_loss = torch.tensor(0.0, device=target_img.device)
        last_dice = 0.0

        for k in range(self.num_steps):
            canvas_prev = canvas.detach()
            s_k = self.predict_step(target_img, canvas_prev, k)
            ink_k = self.renderer(s_k)
            canvas = canvas_prev + (1.0 - canvas_prev) * ink_k

            # Прогрессивный фокус: первые шаги — крупная форма, потом — резкие детали
            sigma = 2.0 if k < 2 else (0.8 if k < 5 else 0.0)
            c_s = gaussian_blur_2d(canvas, sigma)
            t_s = gaussian_blur_2d(target_img, sigma)

            dice = soft_dice_loss(c_s, t_s)
            l1 = F.l1_loss(c_s, t_s)

            # Запрещаем рисовать поверх уже нарисованных линий!
            overlap_pen = (canvas_prev * ink_k).mean()
            dc_reg = (s_k[..., 4:8] ** 2).mean()
            chord = torch.norm(s_k[..., 2:4] - s_k[..., 0:2], dim=-1)
            short_pen = F.relu(0.05 - chord).mean()

            step_loss = (0.75 * dice + 0.25 * l1) + 1.5 * overlap_pen + 0.05 * dc_reg + 0.12 * short_pen
            total_loss = total_loss + step_loss
            last_dice = dice.item()

        avg_loss = total_loss / self.num_steps
        return avg_loss, {"loss": avg_loss.item(), "dice": last_dice}