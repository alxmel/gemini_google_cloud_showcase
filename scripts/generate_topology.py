"""Generate the sanitized Cloud Network & Application Topology PNG diagram.

Usage:
    uv run --no-project --with matplotlib python scripts/generate_topology.py
    uv run --no-project --with matplotlib python scripts/generate_topology.py --output cloud_network_topology.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

# Palette (Google Cloud inspired)
BLUE = "#1A73E8"
BLUE_LIGHT = "#E8F0FE"
BLUE_DARK = "#174EA6"
GREEN = "#1E8E3E"
GREEN_LIGHT = "#E6F4EA"
GREEN_DARK = "#137333"
PURPLE = "#7627BB"
PURPLE_LIGHT = "#F3E8FD"
RED = "#D93025"
RED_LIGHT = "#FCE8E6"
AMBER = "#E37400"
AMBER_LIGHT = "#FEF7E0"
YELLOW = "#F9AB00"
TEAL = "#0F766E"
SLATE = "#202124"
MUTED = "#5F6368"
BORDER_GRAY = "#9AA0A6"
BG_GRAY = "#F8F9FA"
WHITE = "#FFFFFF"


def draw_rounded_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str = WHITE,
    ec: str = BORDER_GRAY,
    lw: float = 1.6,
    ls: str = "-",
    pad: float = 0.04,
    zorder: int = 2,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size=0.14",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_icon_badge(
    ax: plt.Axes,
    cx: float,
    cy: float,
    label: str,
    *,
    bg: str,
    fg: str = WHITE,
    r: float = 0.27,
    zorder: int = 6,
) -> None:
    box = FancyBboxPatch(
        (cx - r, cy - r),
        2 * r,
        2 * r,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        facecolor=bg,
        edgecolor="none",
        zorder=zorder,
    )
    ax.add_patch(box)
    ax.text(
        cx,
        cy,
        label,
        ha="center",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color=fg,
        family="DejaVu Sans",
        zorder=zorder + 1,
    )


def draw_step_badge(
    ax: plt.Axes,
    cx: float,
    cy: float,
    num: str,
    *,
    bg: str = TEAL,
    zorder: int = 10,
) -> None:
    circ = Circle((cx, cy), radius=0.17, facecolor=bg, edgecolor=WHITE, linewidth=1.3, zorder=zorder)
    ax.add_patch(circ)
    ax.text(
        cx,
        cy,
        num,
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color=WHITE,
        zorder=zorder + 1,
    )


def draw_lock_badge(
    ax: plt.Axes,
    cx: float,
    cy: float,
    *,
    color: str = GREEN,
    zorder: int = 11,
) -> None:
    circ = Circle((cx, cy), radius=0.20, facecolor=WHITE, edgecolor=color, linewidth=1.7, zorder=zorder)
    ax.add_patch(circ)
    body = Rectangle((cx - 0.085, cy - 0.095), 0.17, 0.12, facecolor=color, edgecolor="none", zorder=zorder + 1)
    ax.add_patch(body)
    shackle = FancyBboxPatch(
        (cx - 0.055, cy + 0.015),
        0.11,
        0.08,
        boxstyle="round,pad=0.0,rounding_size=0.05",
        facecolor="none",
        edgecolor=color,
        linewidth=1.5,
        zorder=zorder + 1,
    )
    ax.add_patch(shackle)


def draw_service_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    title: str,
    subtitle: str,
    lines: list[str],
    accent: str,
    badge_text: str,
    footer: str | None = None,
    fc: str = WHITE,
    zorder: int = 4,
) -> None:
    draw_rounded_box(ax, x, y, w, h, fc=fc, ec=accent, lw=1.8, pad=0.02, zorder=zorder)
    draw_icon_badge(ax, x + 0.45, y + h - 0.56, badge_text, bg=accent, zorder=zorder + 2)

    tx = x + 0.88
    ax.text(
        tx,
        y + h - 0.34,
        title,
        ha="left",
        va="center",
        fontsize=9.6,
        fontweight="bold",
        color=SLATE,
        zorder=zorder + 2,
    )
    ax.text(
        tx,
        y + h - 0.62,
        subtitle,
        ha="left",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color=accent,
        zorder=zorder + 2,
    )
    for idx, line in enumerate(lines):
        ax.text(
            tx,
            y + h - 0.90 - idx * 0.26,
            line,
            ha="left",
            va="center",
            fontsize=7.1,
            color=MUTED,
            zorder=zorder + 2,
        )

    if footer:
        fy = y + 0.14
        fh = 0.34
        draw_rounded_box(
            ax,
            x + 0.16,
            fy,
            w - 0.32,
            fh,
            fc="#F1F3F4",
            ec="#DADCE0",
            lw=0.9,
            pad=0.0,
            zorder=zorder + 1,
        )
        ax.text(
            x + w / 2,
            fy + fh / 2,
            footer,
            ha="center",
            va="center",
            fontsize=7.2,
            fontweight="bold",
            color=SLATE,
            zorder=zorder + 2,
        )


def draw_arrow(
    ax: plt.Axes,
    p1: tuple[float, float],
    p2: tuple[float, float],
    *,
    color: str = BLUE,
    ls: str = "-",
    lw: float = 1.9,
    style: str = "-|>",
    zorder: int = 8,
) -> None:
    arrow = FancyArrowPatch(
        p1,
        p2,
        arrowstyle=style,
        mutation_scale=13,
        color=color,
        linestyle=ls,
        linewidth=lw,
        shrinkA=2,
        shrinkB=2,
        zorder=zorder,
    )
    ax.add_patch(arrow)


def draw_label_pill(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    *,
    ec: str = BLUE,
    fg: str = BLUE_DARK,
    fc: str = WHITE,
    fontsize: float = 6.9,
    zorder: int = 9,
) -> None:
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color=fg,
        bbox={"boxstyle": "round,pad=0.26,rounding_size=0.12", "facecolor": fc, "edgecolor": ec, "linewidth": 1.1},
        zorder=zorder,
    )


def generate_topology(output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(20.5, 10.6), dpi=200)
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor(WHITE)
    ax.set_xlim(0, 24.4)
    ax.set_ylim(0, 11.4)
    ax.axis("off")

    # Top 4-color Google Cloud accent bar
    bar_y, bar_h = 11.24, 0.16
    ax.add_patch(Rectangle((0.0, bar_y), 6.1, bar_h, facecolor=BLUE, edgecolor="none"))
    ax.add_patch(Rectangle((6.1, bar_y), 6.1, bar_h, facecolor=RED, edgecolor="none"))
    ax.add_patch(Rectangle((12.2, bar_y), 6.1, bar_h, facecolor=YELLOW, edgecolor="none"))
    ax.add_patch(Rectangle((18.3, bar_y), 6.1, bar_h, facecolor=GREEN, edgecolor="none"))

    # Header Title & Sanitized Subtitle
    ax.text(
        0.38,
        10.76,
        "Cloud Network & Application Topology — Medicare Outreach AI Showcase",
        fontsize=17.5,
        fontweight="bold",
        color=SLATE,
        ha="left",
        va="center",
    )
    ax.text(
        0.38,
        10.34,
        "GCP Project: <YOUR_PROJECT_ID>   |   Region: <REGION>   |   Vertex AI: global   |   "
        "Zero-Trust OIDC Service Mesh & MLOps Level 1 Continual Training",
        fontsize=9.4,
        color=MUTED,
        ha="left",
        va="center",
    )

    # ------------------------------------------------------------------
    # Outer Zones
    # ------------------------------------------------------------------
    # 1. External / Internet
    draw_rounded_box(ax, 0.38, 1.10, 3.10, 8.70, fc=BG_GRAY, ec=BORDER_GRAY, lw=1.4, ls="--", pad=0.05, zorder=1)
    ax.text(1.93, 9.50, "EXTERNAL / INTERNET", fontsize=8.4, fontweight="bold", color=MUTED, ha="center", va="center")

    # 2. Main GCP Boundary
    draw_rounded_box(ax, 4.35, 1.10, 19.65, 8.70, fc="#F5F9FF", ec=BLUE, lw=2.0, pad=0.05, zorder=1)
    header_bar = FancyBboxPatch(
        (4.35, 9.30),
        19.65,
        0.50,
        boxstyle="round,pad=0.05,rounding_size=0.12",
        facecolor=BLUE,
        edgecolor=BLUE,
        linewidth=1.0,
        zorder=2,
    )
    ax.add_patch(header_bar)
    ax.text(
        4.65,
        9.55,
        "GOOGLE CLOUD PLATFORM  •  Serverless Project: <YOUR_PROJECT_ID> (<REGION>)",
        fontsize=9.6,
        fontweight="bold",
        color=WHITE,
        ha="left",
        va="center",
        zorder=3,
    )

    # 2a. Google Front End
    draw_rounded_box(ax, 4.62, 4.30, 3.18, 4.70, fc="#EEF5FD", ec=BLUE, lw=1.3, ls="--", pad=0.03, zorder=2)
    ax.text(6.21, 8.72, "GOOGLE FRONT END", fontsize=8.2, fontweight="bold", color=BLUE_DARK, ha="center", va="center", zorder=3)

    # 2b. Public Presentation Tier (DMZ)
    draw_rounded_box(ax, 8.65, 4.30, 4.25, 4.70, fc="#EEF5FD", ec=BLUE, lw=1.3, ls="--", pad=0.03, zorder=2)
    ax.text(
        10.775,
        8.72,
        "PUBLIC PRESENTATION TIER (DMZ)",
        fontsize=8.2,
        fontweight="bold",
        color=BLUE_DARK,
        ha="center",
        va="center",
        zorder=3,
    )

    # 2c. Private Zero-Trust IAM Zone
    draw_rounded_box(ax, 13.95, 1.38, 9.78, 7.62, fc="#EDF7F0", ec=GREEN, lw=1.6, ls="--", pad=0.03, zorder=2)
    ax.text(
        18.84,
        8.72,
        "PRIVATE ZERO-TRUST IAM ZONE  (--no-allow-unauthenticated  •  Google OIDC Mesh)",
        fontsize=8.1,
        fontweight="bold",
        color=GREEN_DARK,
        ha="center",
        va="center",
        zorder=3,
    )

    # ------------------------------------------------------------------
    # Service / Component Cards
    # ------------------------------------------------------------------
    # External: Web Browser
    draw_service_card(
        ax,
        0.58,
        6.50,
        2.70,
        1.90,
        title="Web Browser",
        subtitle="User / Reviewer",
        lines=["HTTPS + WebSocket", "TLS 1.3 Client"],
        accent="#3C4043",
        badge_text="WEB",
    )

    # External: MLOps CLI / UI
    draw_service_card(
        ax,
        0.58,
        1.68,
        2.70,
        1.90,
        title="MLOps CLI / UI",
        subtitle="Operator Trigger",
        lines=["gcloud / Console", "retrain | reset"],
        accent=RED,
        badge_text="CLI",
    )

    # GFE: Cloud Run GFE
    draw_service_card(
        ax,
        4.82,
        6.50,
        2.78,
        1.90,
        title="Cloud Run GFE",
        subtitle="TLS / WSS Proxy",
        lines=["Ingress: all (:443)", "Managed TLS Cert"],
        accent=BLUE,
        badge_text="GFE",
    )

    # GFE: IAM Edge Firewall
    draw_rounded_box(ax, 4.82, 4.58, 2.78, 1.44, fc=RED_LIGHT, ec=RED, lw=1.6, pad=0.02, zorder=4)
    ax.text(6.21, 5.66, "IAM Edge Firewall", fontsize=9.0, fontweight="bold", color=RED, ha="center", va="center", zorder=5)
    ax.text(6.21, 5.26, "Direct Public Requests", fontsize=7.6, color=SLATE, ha="center", va="center", zorder=5)
    ax.text(6.21, 4.94, "to Private Tier  →  403", fontsize=7.8, fontweight="bold", color=RED, ha="center", va="center", zorder=5)

    # DMZ: outreach-ui
    draw_service_card(
        ax,
        8.88,
        6.34,
        3.80,
        2.06,
        title="outreach-ui",
        subtitle="Cloud Run Service • :8080",
        lines=["Streamlit • Session Affinity", "Login Gate + Model Status Badge"],
        accent=BLUE,
        badge_text="UI",
        footer="IAM SA: outreach-ui-sa",
    )

    # DMZ: Secret Manager
    draw_service_card(
        ax,
        8.88,
        4.52,
        3.80,
        1.36,
        title="Secret Manager",
        subtitle="Managed Credential Vault",
        lines=["streamlit-auth-username / pass", "Role: secretmanager.secretAccessor"],
        accent=AMBER,
        badge_text="KEY",
        fc=AMBER_LIGHT,
    )

    # Private Zone: outreach-agent
    draw_service_card(
        ax,
        14.22,
        6.34,
        4.15,
        2.06,
        title="outreach-agent",
        subtitle="Cloud Run Service • :8080",
        lines=["FastAPI + Strands Agents SDK", "4 @tools: status, rank, eval, what-if"],
        accent=PURPLE,
        badge_text="AGT",
        footer="IAM SA: outreach-agent-sa",
    )

    # Private Zone: Vertex AI (global)
    draw_service_card(
        ax,
        14.22,
        4.14,
        4.15,
        1.54,
        title="Vertex AI (global)",
        subtitle="Managed Foundation Model API",
        lines=["gemini-4-hydrogen (thinking=HIGH)", "Role: roles/aiplatform.user (ADC)"],
        accent=PURPLE,
        badge_text="VTX",
        fc=PURPLE_LIGHT,
    )

    # Private Zone: outreach-retrain-job
    draw_service_card(
        ax,
        14.22,
        1.64,
        4.15,
        2.02,
        title="outreach-retrain-job",
        subtitle="Cloud Run Job • Batch CT",
        lines=["pipeline.py (bootstrap | retrain | reset)", "2026 MAE=6.69 • +15.3% Checkup Lift"],
        accent=RED,
        badge_text="JOB",
        footer="IAM SA: outreach-retrain-sa",
    )

    # Private Zone: outreach-model
    draw_service_card(
        ax,
        19.58,
        6.34,
        3.90,
        2.06,
        title="outreach-model",
        subtitle="Cloud Run Service • :8080",
        lines=["FastAPI + scikit-learn Pipeline", "StandardScaler + RidgeCV (/predict)"],
        accent=GREEN,
        badge_text="ML",
        footer="IAM SA: outreach-model-sa",
    )

    # Private Zone: Cloud Storage Registry
    gcs_x, gcs_y, gcs_w, gcs_h = 19.58, 1.64, 3.90, 4.04
    draw_rounded_box(ax, gcs_x, gcs_y, gcs_w, gcs_h, fc=WHITE, ec=GREEN, lw=1.8, pad=0.02, zorder=4)
    draw_icon_badge(ax, gcs_x + 0.45, gcs_y + gcs_h - 0.48, "GCS", bg=GREEN, zorder=6)
    ax.text(
        gcs_x + 0.88,
        gcs_y + gcs_h - 0.30,
        "Cloud Storage",
        ha="left",
        va="center",
        fontsize=9.6,
        fontweight="bold",
        color=SLATE,
        zorder=6,
    )
    ax.text(
        gcs_x + 0.88,
        gcs_y + gcs_h - 0.58,
        "gs://<YOUR_MLOPS_BUCKET>",
        ha="left",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color=GREEN_DARK,
        zorder=6,
    )

    # Sub-pills inside Cloud Storage
    gcs_items = [
        ("data/  •  2014–2025 + 2026 CSVs", "#F1F3F4", "#BDC1C6", SLATE),
        ("v1_2014_2024/  (Immutable • 2026)", BLUE_LIGHT, BLUE, BLUE_DARK),
        ("v2_2014_2025/  (Retrained • 2027)", GREEN_LIGHT, GREEN, GREEN_DARK),
        ("active_version.json  (Atomic Pointer)", AMBER_LIGHT, AMBER, "#B06000"),
    ]
    for idx, (label, pill_fc, pill_ec, pill_fg) in enumerate(gcs_items):
        py = gcs_y + 2.58 - idx * 0.72
        draw_rounded_box(
            ax,
            gcs_x + 0.18,
            py,
            gcs_w - 0.36,
            0.52,
            fc=pill_fc,
            ec=pill_ec,
            lw=1.1,
            pad=0.0,
            zorder=5,
        )
        ax.text(
            gcs_x + gcs_w / 2,
            py + 0.26,
            label,
            ha="center",
            va="center",
            fontsize=7.0,
            fontweight="bold",
            color=pill_fg,
            zorder=6,
        )

    # ------------------------------------------------------------------
    # Flows & Numbered Badges (1–9) — Placed in Dedicated Corridors
    # ------------------------------------------------------------------
    # 1. Browser -> GFE (corridor x: 3.28 .. 4.82)
    draw_arrow(ax, (3.31, 7.42), (4.80, 7.42), color=BLUE)
    draw_label_pill(ax, 3.92, 7.86, "HTTPS\n:443", ec=BLUE, fg=BLUE_DARK)
    draw_step_badge(ax, 3.92, 7.05, "1", bg=TEAL)

    # 2. GFE -> outreach-ui (corridor x: 7.60 .. 8.88)
    draw_arrow(ax, (7.63, 7.42), (8.86, 7.42), color=BLUE)
    draw_label_pill(ax, 8.23, 7.86, "WSS\n:8080", ec=BLUE, fg=BLUE_DARK)
    draw_step_badge(ax, 8.23, 7.05, "2", bg=TEAL)

    # DENY dashed red arrow from IAM Edge Firewall right edge
    draw_arrow(ax, (7.63, 5.26), (8.55, 5.26), color=RED, ls="--", lw=1.5)
    ax.text(8.10, 5.48, "DENY", fontsize=7.0, fontweight="bold", color=RED, ha="center", va="center", zorder=9)

    # 3. Secret Manager -> outreach-ui (vertical corridor y: 5.88 .. 6.34)
    draw_arrow(ax, (10.78, 5.90), (10.78, 6.32), color=AMBER, ls="--", lw=1.6)
    draw_label_pill(ax, 11.65, 6.11, "--set-secrets", ec=AMBER, fg="#B06000", fc=AMBER_LIGHT, fontsize=6.8)
    draw_step_badge(ax, 10.12, 6.11, "3", bg=AMBER)

    # 4. outreach-ui -> outreach-agent (corridor x: 12.68 .. 14.22)
    draw_arrow(ax, (12.70, 7.42), (14.20, 7.42), color=BLUE)
    draw_label_pill(ax, 13.34, 7.90, "OIDC JWT\nPOST /chat", ec=BLUE, fg=BLUE_DARK)
    draw_lock_badge(ax, 13.95, 7.42, color=GREEN)
    draw_step_badge(ax, 13.34, 7.00, "4", bg=TEAL)

    # 5. outreach-agent <-> Vertex AI (vertical corridor y: 5.68 .. 6.34)
    draw_arrow(ax, (16.30, 6.32), (16.30, 5.70), color=PURPLE, style="<|-|>", lw=1.8)
    draw_label_pill(ax, 17.32, 6.01, "REST/gRPC (ADC)", ec=PURPLE, fg=PURPLE, fc=PURPLE_LIGHT, fontsize=6.9)
    draw_step_badge(ax, 15.65, 6.01, "5", bg=PURPLE)

    # 6. outreach-agent -> outreach-model (corridor x: 18.37 .. 19.58)
    draw_arrow(ax, (18.39, 7.42), (19.56, 7.42), color=BLUE)
    draw_label_pill(ax, 18.97, 7.90, "OIDC JWT\nPOST /predict", ec=BLUE, fg=BLUE_DARK, fontsize=6.6)
    draw_step_badge(ax, 18.97, 7.00, "6", bg=TEAL)

    # 7. MLOps CLI/UI -> outreach-retrain-job (corridor x: 3.28 .. 14.22)
    draw_arrow(ax, (3.31, 2.62), (14.20, 2.62), color=RED, ls="--", lw=1.8)
    draw_label_pill(
        ax,
        8.65,
        3.02,
        "Control Trigger: gcloud run jobs execute outreach-retrain-job (--mode=retrain | --mode=reset)",
        ec=RED,
        fg=RED,
        fc=RED_LIGHT,
        fontsize=7.0,
    )
    draw_lock_badge(ax, 13.95, 2.62, color=RED)
    draw_step_badge(ax, 8.65, 2.26, "7", bg=RED)

    # 8. outreach-retrain-job <-> Cloud Storage (corridor x: 18.37 .. 19.58)
    draw_arrow(ax, (18.39, 2.62), (19.56, 2.62), color=TEAL, ls="--", style="<|-|>", lw=1.7)
    draw_label_pill(ax, 18.97, 3.16, "Blob R/W\n(objectAdmin)", ec=TEAL, fg=TEAL, fc=GREEN_LIGHT, fontsize=6.4)
    draw_step_badge(ax, 18.97, 2.18, "8", bg=TEAL)

    # 9. Cloud Storage -> outreach-model (vertical corridor y: 5.68 .. 6.34)
    draw_arrow(ax, (21.53, 5.70), (21.53, 6.32), color=TEAL, ls="--", lw=1.8)
    draw_label_pill(ax, 22.58, 6.01, "Hot-Reload (<2s)\n(objectViewer)", ec=TEAL, fg=TEAL, fc=GREEN_LIGHT, fontsize=6.6)
    draw_step_badge(ax, 20.88, 6.01, "9", bg=TEAL)

    # ------------------------------------------------------------------
    # Bottom Legend
    # ------------------------------------------------------------------
    ax.plot([0.38, 24.00], [0.80, 0.80], color="#DADCE0", linewidth=1.0)
    ax.plot([0.50, 1.35], [0.42, 0.42], color=BLUE, linewidth=2.2)
    ax.text(
        1.52,
        0.42,
        "Synchronous Data / Request Plane (HTTPS / WSS / OIDC)",
        fontsize=8.2,
        fontweight="bold",
        color=SLATE,
        ha="left",
        va="center",
    )
    ax.plot([8.85, 9.70], [0.42, 0.42], color=TEAL, linewidth=2.0, linestyle="--")
    ax.text(
        9.88,
        0.42,
        "Control, Secret Mount & MLOps Artifact Plane (GCS / Secret Manager)",
        fontsize=8.2,
        fontweight="bold",
        color=SLATE,
        ha="left",
        va="center",
    )
    draw_lock_badge(ax, 18.15, 0.42, color=GREEN)
    ax.text(
        18.46,
        0.42,
        "IAM Perimeter Gate (roles/run.invoker • scale-to-zero min=0)",
        fontsize=8.2,
        fontweight="bold",
        color=SLATE,
        ha="left",
        va="center",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight", pad_inches=0.14, facecolor=WHITE)
    plt.close(fig)
    print(f"Saved clean topology diagram to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Cloud Network & Application Topology diagram.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("cloud_network_topology.png"),
        help="Destination path for the rendered PNG image.",
    )
    args = parser.parse_args()
    generate_topology(args.output)


if __name__ == "__main__":
    main()
