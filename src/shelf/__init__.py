"""SHELF - Smart Handling, Error-detection and Lateness Forecasting.

A reproducible ML pipeline for a footwear-warehouse order-picking dataset.

The package is organized into clear, single-responsibility modules:

    config      - paths, constants, random seed (one place to change settings)
    data_io     - load and clean the raw CSV tables
    geometry    - warehouse coordinates + route-distance calculation
    features    - build the per-order feature table + the regression target
    baselines   - transparent non-ML baselines to beat
    models      - train/compare ML models (linear -> trees -> neural net)
    anomaly     - retrieval anomaly detection (unsupervised)
    simulate    - order-batching / route policy simulation
    evaluate    - metrics and plotting helpers
    pipeline    - the integrated entry point that runs everything

Design goal: a student should be able to read any module top-to-bottom and
understand *why* each step happens, not just *what* it does.
"""

__version__ = "0.1.0"
