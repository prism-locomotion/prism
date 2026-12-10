"""Annotate the retargeted dataset with gait semantics and build the per-gait footfall templates.

    python scripts/label_gaits.py [--dataset resources/datasets/go2_dog]
Writes into every clip .pt: gait_id (T,), stride_phase (T,), stride_freq (T,), cmd_vel (T, 3), gait_valid (T,)
and the dataset-level resources/datasets/go2_dog/gait_info.json (+ plots/gait_*.png).
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from dataclasses import asdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prism import PRISM_DATASETS_DIR  # noqa: E402
from prism.gait.labeling import (GAIT_NAMES, GAIT_ID, COMMANDABLE_GAITS, extract_strides, frame_labels, build_templates,  # noqa: E402
                               template_contact, LEGS)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default=os.path.join(PRISM_DATASETS_DIR, "go2_dog"))
    p.add_argument("--min_seconds", type=float, default=30.0, help="minimum data (unmirrored) for a commandable gait")
    args = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    info = json.load(open(os.path.join(args.dataset, "dataset_info.json")))
    dt = info["dt"]
    all_strides, all_strides_unmirrored = [], []
    seconds_per_gait = defaultdict(float)
    frames_per_gait = defaultdict(int)
    for c in info["clips"]:
        path = os.path.join(args.dataset, c["name"] + ".pt")
        d = torch.load(path)
        states, contact = d["states"].numpy(), d["foot_contact"].numpy()
        strides = extract_strides(contact, states, dt)
        gait, psi, freq, cmd, valid = frame_labels(states.shape[0], strides, states, dt)
        d.update({"gait_id": torch.from_numpy(gait), "stride_phase": torch.from_numpy(psi), "stride_freq": torch.from_numpy(freq),
                  "cmd_vel": torch.from_numpy(cmd), "gait_valid": torch.from_numpy(valid)})
        torch.save(d, path)
        all_strides += strides
        if not c["mirrored"]:
            all_strides_unmirrored += strides
            for g in range(len(GAIT_NAMES)):
                n = int((gait == g).sum())
                frames_per_gait[GAIT_NAMES[g]] += n
                seconds_per_gait[GAIT_NAMES[g]] += n * dt

    templates = build_templates(all_strides, dt)  # mirrored strides included (symmetrises turning)
    commandable = [g for g in COMMANDABLE_GAITS if g in templates and seconds_per_gait[g] >= args.min_seconds]
    print("frames per gait (unmirrored):")
    for g in GAIT_NAMES:
        print(f"  {g:10s} {seconds_per_gait[g]:7.1f} s")
    print("templates:")
    for g, t in templates.items():
        flag = "" if g in commandable else "  (not commandable: too little data)"
        print(f"  {g:10s} strides={t.num_strides:4d} touchdown FL/FR/RL/RR={np.round(t.touchdown, 2)} duty={np.round(t.duty, 2)} "
              f"speed[{t.speed_range[0]:.2f},{t.speed_range[1]:.2f}] m/s yaw[{t.yaw_rate_range[0]:.2f},{t.yaw_rate_range[1]:.2f}] "
              f"freq={t.freq_fit[0]:.2f}+{t.freq_fit[1]:.2f}*v Hz{flag}")
    gait_info = {"gait_names": GAIT_NAMES, "commandable": commandable, "seconds_per_gait_unmirrored": dict(seconds_per_gait),
                 "templates": {g: asdict(t) for g, t in templates.items()}}
    with open(os.path.join(args.dataset, "gait_info.json"), "w") as f:
        json.dump(gait_info, f, indent=2)

    # ---- plots -------------------------------------------------------------------------------------------------
    plot_dir = os.path.join(args.dataset, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    gaits = list(templates.keys())
    fig, axes = plt.subplots(2, len(gaits), figsize=(4 * len(gaits), 6))
    axes = np.array(axes).reshape(2, -1)
    psi = np.linspace(0, 1, 200)
    for i, g in enumerate(gaits):
        t = templates[g]
        ct = template_contact(t, psi)
        ax = axes[0, i]
        for leg in range(4):
            on = psi[ct[:, leg]]
            ax.scatter(on, np.full_like(on, 3 - leg), s=8, marker="s", c=f"C{leg}")
        ax.set_yticks(range(4)); ax.set_yticklabels(LEGS[::-1]); ax.set_xlim(0, 1); ax.set_title(f"{g} template (n={t.num_strides})")
        ax.set_xlabel("stride phase")
        ss = [s for s in all_strides if s.gait == g]
        v = np.array([s.cmd[0] for s in ss]); f = np.array([s.freq for s in ss])
        axes[1, i].scatter(v, f, s=4, alpha=0.4)
        vv = np.linspace(max(v.min(), 0), v.max(), 10)
        axes[1, i].plot(vv, t.freq_fit[0] + t.freq_fit[1] * vv, "r")
        axes[1, i].set_xlabel("forward speed [m/s]"); axes[1, i].set_ylabel("stride frequency [Hz]")
    fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "gait_templates.png"), dpi=100); plt.close(fig)

    # Hildebrand plot: hind-fore lag vs duty for all strides
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, g in enumerate(gaits):
        ss = [s for s in all_strides_unmirrored if s.gait == g]
        lag = [(1.0 - s.phases[2]) % 1.0 for s in ss]; du = [np.mean(s.duty) for s in ss]
        ax.scatter(lag, du, s=6, label=f"{g} ({len(ss)})")
    ax.set_xlabel("hind-fore lag (RL touchdown relative to FL, cycles)"); ax.set_ylabel("mean duty factor"); ax.legend()
    ax.set_title("Hildebrand gait diagram of the retargeted dog data")
    fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "gait_hildebrand.png"), dpi=100); plt.close(fig)
    print("saved gait_info.json and plots")


if __name__ == "__main__":
    main()
