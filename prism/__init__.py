"""PRISM: a gait-preserving Fourier motion prior for quadrupedal locomotion on complex terrain."""
import os

PRISM_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRISM_RESOURCES_DIR = os.path.join(PRISM_ROOT_DIR, "resources")
PRISM_LOGS_DIR = os.path.join(PRISM_ROOT_DIR, "logs")
PRISM_DATASETS_DIR = os.path.join(PRISM_RESOURCES_DIR, "datasets")
