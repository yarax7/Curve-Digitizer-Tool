"""Learned curve extraction (tier C_model): a small segmentation network that marks which pixels
belong to data curves and which curve each pixel belongs to.

    synth.py     random scientific plots with exact per-curve pixel masks
    real.py      training masks from real paper figures whose vector layer gives the exact curves
    net.py       the network (U-Net, trained from scratch: no download needed, works offline)
    train.py     training (GPU when available)
    infer.py     image -> curve instances -> series in the same format as the other tiers
    evaluate.py  held-out comparison against the exact vector curves (rules vs model)
"""
