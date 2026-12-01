import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from pathlib import Path


OUT = Path("documentation/Report/Fig/graphical_abstract.jpg")


def _draw_box(ax, x, y, w, h, title, header_color, body_bg, bullets):
    # Outer container
    outer = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.025",
        facecolor=body_bg, edgecolor=header_color, linewidth=1.8, zorder=2,
    )
    ax.add_patch(outer)
    # Header bar
    hh = 0.095
    hdr = FancyBboxPatch(
        (x, y + h - hh), w, hh, boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor=header_color, edgecolor=header_color, linewidth=1.2, zorder=3,
    )
    ax.add_patch(hdr)
    ax.text(x + w / 2, y + h - hh / 2, title, ha="center", va="center", color="white", fontsize=9.8, fontweight="bold", zorder=4)
    ty = y + h - hh - 0.042
    for line in bullets:
        ax.text(x + 0.018, ty, f"• {line}", ha="left", va="top", color="#0f172a", fontsize=8.0, linespacing=1.24, zorder=4)
        ty -= 0.062 * (1 + line.count("\n"))


def main(out_path=OUT):
    fig, ax = plt.subplots(figsize=(14.5, 6.4), facecolor="white", dpi=300)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(
        0.5, 0.945, "Intelligent Context Router (ICR) — Seminar 6 Architecture",
        ha="center", va="center", fontsize=15.5, fontweight="bold", color="#0f172a",
    )
    ax.text(
        0.5, 0.895, "ML query routing + bounded neuro-symbolic FHIR tools under token budgets with Tier-1/Tier-2 verification",
        ha="center", va="center", fontsize=10.3, color="#475569",
    )

    boxes = [
        (
            0.02, 0.36, 0.175, 0.46,
            "1. Verified FHIR Input", "#1d4ed8", "#eff6ff",
            [
                "Synthea R4 (112 pts;\n80 dev / 32 eval)",
                "Med. 684k eval tokens\n(30/32 > 128k window)",
                "SHA-256 snapshot check\n& RFC 6901 indexing",
            ],
        ),
        (
            0.215, 0.36, 0.175, 0.46,
            "2. Option A v2 Proj.", "#0f766e", "#f0fdfa",
            [
                "17 clinical types +\ndecoded DocRef notes",
                "Billing/admin excluded\nby default (raw counts)",
                "Lossless @prefixes &\n@patient compression",
            ],
        ),
        (
            0.41, 0.36, 0.185, 0.46,
            "3. Router & FHIR Tools", "#7c3aed", "#f5f3ff",
            [
                "System One ML Router\n(0.954 F1, 0.84 ms)",
                "Planner <=2 rounds +\npatient code discovery",
                "Extremes, joins, safety,\n& unindexed Option A",
            ],
        ),
        (
            0.615, 0.36, 0.185, 0.46,
            "4. Summarizer & Verif.", "#b45309", "#fffbeb",
            [
                "<=4k Context Pack +\nCompleteness Cert.",
                "Compact citations ->\nRFC 6901 Tier-1",
                "Tier-2 numeric/date &\nmax-1 repair (0.975)",
            ],
        ),
        (
            0.82, 0.36, 0.16, 0.46,
            "5. Workbench UI", "#15803d", "#f0fdf4",
            [
                "Local HTTP workbench\n(Portkey/OpenAI/Local)",
                "Safety banner, Cert. &\ntool trace inspection",
                "Click claims to view\nraw FHIR JSON entry",
            ],
        ),
    ]

    for spec in boxes:
        _draw_box(ax, *spec)

    for spec1, spec2 in zip(boxes, boxes[1:]):
        x1, y1, w1, h1 = spec1[:4]
        x2, y2, w2, h2 = spec2[:4]
        arr = FancyArrowPatch(
            (x1 + w1 + 0.005, y1 + h1 / 2), (x2 - 0.005, y2 + h2 / 2),
            arrowstyle="-|>,head_width=0.35,head_length=0.45",
            mutation_scale=14, color="#334155", linewidth=1.8, zorder=5,
        )
        ax.add_patch(arr)

    # Implemented Seminar 6 Neuro-Symbolic Layer strip
    impl_box = FancyBboxPatch(
        (0.02, 0.12), 0.96, 0.17, boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#f8fafc", edgecolor="#334155", linewidth=1.5, zorder=2,
    )
    ax.add_patch(impl_box)
    ax.text(
        0.5, 0.258,
        "Implemented Seminar 6 Guarantees (seminar6-runtime-v9 · 99.13% Raw Token Reduction)",
        ha="center", va="center", fontsize=9.6, fontweight="bold", color="#0f172a", zorder=3,
    )
    ax.text(
        0.26, 0.18,
        "• Zero hardcoded synonym dicts: LLM expanded_terms grounded\n"
        "  via discover_patient_codes (1.000 synonym recall on 32 eval pts)\n"
        "• Always-on Safety Context & deduplicated same-time collisions",
        ha="center", va="center", fontsize=8.2, color="#1e293b", linespacing=1.35, zorder=3,
    )
    ax.text(
        0.74, 0.18,
        "• Completeness Certificate proves exact scan scope (1.000 true-neg safety)\n"
        "• Held-out 32-pt ablation vs Long-Ctx <=128k (27/32 overflow; 5.36x costlier)\n"
        "• Deferred to Seminar 7: containerized multi-patient upload & adaptive packs",
        ha="center", va="center", fontsize=8.2, color="#1e293b", linespacing=1.35, zorder=3,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
