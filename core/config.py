"""Paths and constants. Every other file imports them from here.

Must match the training code exactly (see CLAUDE.md):
ELA quality 90, ELA scale 20, crop 128 x 512, 6-channel input (RGB + ELA), ImageNet normalisation.
Cut-offs are read from model/metrics.json, never hard-coded.
"""
