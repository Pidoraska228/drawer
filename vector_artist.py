import math
import torch
import torch.nn as nn
import torch.nn.functional as F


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
        alpha_thresh: float = 0.30,
        stroke_color: str = "#16161A",
    ) -> str:
        if strokes.dim() == 3:
            strokes = strokes[0]

        p0, c1, c2, p1, w, alpha = BezierStrokeTokenizer.decode_control_points(strokes.detach().cpu())
        half = canvas_size / 2.0

        def to_px(pt):
            return half + pt[0].item() * half, half + pt[1].item() * half

        paths = []
        for i in range(strokes.size(0)):
            a = alpha[i, 0].item()
            if a < alpha_thresh:
                continue
            x0, y0 = to_px(p0[i])
            cx1, cy1 = to_px(c1[i])
            cx2, cy2 = to_px(c2[i])
            x1, y1 = to_px(p1[i])
            sw = max(0.8, w[i, 0].item() * half * 0.85)
            op = min(1.0, max(0.2, a))
            d = f"M {x0:.2f} {y0:.2f} C {cx1:.2f} {cy1:.2f}, {cx2:.2f} {cy2:.2f}, {x1:.2f} {y1:.2f}"
            paths.append(
                f'<path d="{d}" fill="none" stroke="{stroke_color}" stroke-opacity="{op:.2f}" '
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
        B, N, _ = strokes.shape
        P = self.img_size * self.img_size
        p0, c1, c2, p1, w, alpha = BezierStrokeTokenizer.decode_control_points(strokes)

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

        log_trans = torch.zeros((B, P), device=strokes.device, dtype=strokes.dtype)
        chunk = 8
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            AP = self.grid - A[:, s:e]
            u = ((AP * AB[:, s:e]).sum(-1, keepdim=True) / ab_sq[:, s:e]).clamp(0.0, 1.0)
            diff = AP - u * AB[:, s:e]
            dist_sq = (diff * diff).sum(-1).min(dim=2).values

            ink = alpha[:, s:e] * torch.exp(-dist_sq / (2.0 * (w[:, s:e] ** 2) + 1e-6))
            log_trans = log_trans + torch.log((1.0 - ink.clamp(0.0, 0.98)).clamp(min=1e-4)).sum(dim=1)

        return (1.0 - torch.exp(log_trans)).view(B, 1, self.img_size, self.img_size)


class ResGNBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(8, out_c),
            nn.GELU(),
            nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False),
            nn.GroupNorm(8, out_c),
        )
        self.skip = (
            nn.Sequential(nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False), nn.GroupNorm(8, out_c))
            if (stride != 1 or in_c != out_c)
            else nn.Identity()
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x) + self.skip(x))


class GridStrokeHead(nn.Module):
    """Привязывает каждый штрих строго к координатам его ячейки сетки G x G."""
    def __init__(self, in_c: int, grid_size: int, radius: float, w_min: float, w_max: float):
        super().__init__()
        self.grid_size = grid_size
        self.radius = radius
        self.w_min = w_min
        self.w_max = w_max

        self.head = nn.Sequential(
            nn.Conv2d(in_c, in_c, 3, padding=1),
            nn.GroupNorm(8, in_c),
            nn.GELU(),
            nn.Conv2d(in_c, 10, 1),
        )
        c = torch.linspace(-1.0 + 1.0 / grid_size, 1.0 - 1.0 / grid_size, grid_size)
        gy, gx = torch.meshgrid(c, c, indexing="ij")
        centers = torch.stack([gx, gy], dim=-1).reshape(1, grid_size * grid_size, 2)
        self.register_buffer("centers", centers)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        B = feat.size(0)
        g = F.adaptive_avg_pool2d(feat, (self.grid_size, self.grid_size))
        raw = self.head(g).flatten(2).transpose(1, 2)  # (B, G*G, 10)

        p0 = (self.centers + self.radius * torch.tanh(raw[..., 0:2])).clamp(-0.98, 0.98)
        p1 = (self.centers + self.radius * torch.tanh(raw[..., 2:4])).clamp(-0.98, 0.98)
        dc1 = 0.35 * self.radius * torch.tanh(raw[..., 4:6])
        dc2 = 0.35 * self.radius * torch.tanh(raw[..., 6:8])
        w = self.w_min + (self.w_max - self.w_min) * torch.sigmoid(raw[..., 8:9])
        # Стартуем со смещением +1.0 (alpha ~ 0.73), чтобы все ячейки получили градиент!
        alpha = torch.sigmoid(raw[..., 9:10] + 1.0)
        return torch.cat([p0, p1, dc1, dc2, w, alpha], dim=-1)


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


class GridAnchoredVectorPainter(nn.Module):
    """
    Читерство невозможно:
      Stage 1 (4x4 = 16 штрихов): крупные контуры лица/волос.
      Stage 2 (8x8 = 64 штриха): мелкие черты по остатку (target - canvas_1).
    """
    def __init__(self, img_size: int = 96):
        super().__init__()
        self.backbone_coarse = nn.Sequential(
            ResGNBlock(1, 64, stride=2),
            ResGNBlock(64, 128, stride=2),
            ResGNBlock(128, 256, stride=2),
            ResGNBlock(256, 256, stride=1),
        )
        self.head_coarse = GridStrokeHead(256, grid_size=4, radius=0.55, w_min=0.020, w_max=0.036)

        self.backbone_fine = nn.Sequential(
            ResGNBlock(3, 64, stride=2),
            ResGNBlock(64, 128, stride=2),
            ResGNBlock(128, 256, stride=2),
            ResGNBlock(256, 256, stride=1),
        )
        self.head_fine = GridStrokeHead(256, grid_size=8, radius=0.28, w_min=0.015, w_max=0.028)

        self.renderer = DiffBezierRenderer(img_size=img_size, num_segments=12)

    def forward_stages(self, target_img: torch.Tensor):
        # Этап 1: крупный каркас (16 штрихов)
        s1 = self.head_coarse(self.backbone_coarse(target_img))
        c1 = self.renderer(s1)

        # Этап 2: детали по остаточной карте (64 штриха)
        c1_det = c1.detach()
        residual = (target_img - c1_det).clamp(min=0.0)
        inp2 = torch.cat([target_img, c1_det, residual], dim=1)
        s2 = self.head_fine(self.backbone_fine(inp2))
        ink2 = self.renderer(s2)
        c2 = c1_det + (1.0 - c1_det) * ink2
        return s1, c1, s2, ink2, c2

    @torch.no_grad()
    def paint_full(self, target_img: torch.Tensor) -> torch.Tensor:
        self.eval()
        s1, _, s2, _, _ = self.forward_stages(target_img)
        return torch.cat([s1, s2], dim=1)  # (B, 80, 10)

    def compute_loss(self, target_img: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        s1, c1, s2, ink2, c2 = self.forward_stages(target_img)

        # Этап 1: крупная форма
        c1_b = gaussian_blur_2d(c1, 2.0)
        t_b2 = gaussian_blur_2d(target_img, 2.0)
        loss_s1 = 0.75 * soft_dice_loss(c1_b, t_b2) + 0.25 * F.l1_loss(c1_b, t_b2)

        # Этап 2: точное попадание в глаза, чёлку, подбородок
        loss_s2_sharp = 0.75 * soft_dice_loss(c2, target_img) + 0.25 * F.l1_loss(c2, target_img)
        c2_b = gaussian_blur_2d(c2, 0.9)
        t_b09 = gaussian_blur_2d(target_img, 0.9)
        loss_s2_soft = 0.75 * soft_dice_loss(c2_b, t_b09) + 0.25 * F.l1_loss(c2_b, t_b09)

        # Штраф за рисование второго слоя поверх первого
        overlap_pen = (c1.detach() * ink2).mean()
        # Не даём штрихам превращаться в точки
        chord_1 = torch.norm(s1[..., 2:4] - s1[..., 0:2], dim=-1)
        chord_2 = torch.norm(s2[..., 2:4] - s2[..., 0:2], dim=-1)
        short_pen = F.relu(0.08 - chord_1).mean() + F.relu(0.05 - chord_2).mean()

        total = loss_s1 + loss_s2_sharp + 0.7 * loss_s2_soft + 0.8 * overlap_pen + 0.1 * short_pen
        return total, {
            "loss": total.item(),
            "dice2": soft_dice_loss(c2, target_img).item(),
            "s1": loss_s1.item(),
        }