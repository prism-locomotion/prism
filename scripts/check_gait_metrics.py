"""Self-check of the gait metrics on synthetic foot contacts (CPU, no simulator and no data needed).

Foot contacts of a walk, a pace and a trot are generated from the gait templates of the dogs and are scored against
each of the three templates.  Every sequence has to match its own template (gait match and TF_phase of 1) and must
not match the two other templates (gait match of 0).

    python scripts/check_gait_metrics.py [--speed 0.7]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prism.gait.labeling import template_contact  # noqa: E402
from prism.gait.metrics import stride_metrics, tf_phase  # noqa: E402
from prism.gait.templates import GAITS, dog_template, stride_frequency  # noqa: E402

DT = 0.02  # 50 Hz


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--speed", type=float, default=0.7, help="forward speed in m/s that sets the stride frequencies")
    p.add_argument("--seconds", type=float, default=20.0)
    args = p.parse_args()

    t = np.arange(int(round(args.seconds / DT))) * DT
    states_like = np.zeros((len(t), 13), dtype=np.float32)
    states_like[:, 7] = args.speed                      # forward velocity of the base
    print(f"{'executed':>9s} {'scored as':>10s} {'strides':>8s} {'gait match':>11s} {'TF_phase':>9s} {'phase err':>10s} {'duty err':>9s}")
    passed = True
    for executed in GAITS:
        f = stride_frequency(executed, args.speed)
        contact = template_contact(dog_template(executed), (f * t) % 1.0)          # (T, 4) contacts of FL, FR, RL, RR
        for scored in GAITS:
            m = stride_metrics(contact, states_like, DT, dog_template(scored), scored, stride_frequency(scored, args.speed))
            tf = tf_phase(m["strides"])
            print(f"{executed:>9s} {scored:>10s} {m['num_strides']:8d} {m['gait_match']:11.2f} {tf:9.2f} {m['phase_err']:10.3f} {m['duty_err']:9.3f}")
            if executed == scored:
                passed &= m["num_strides"] > 0 and m["gait_match"] == 1.0 and tf == 1.0
            else:
                passed &= m["num_strides"] > 0 and m["gait_match"] == 0.0
    print("check passed" if passed else "check FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
