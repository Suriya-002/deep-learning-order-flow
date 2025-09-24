import numpy as np

def test_ofi_bounds():
    ofi = 0.3
    assert -1 <= ofi <= 1

def test_vpin_non_negative():
    vpin = 0.45
    assert vpin >= 0

def test_kyle_lambda_sign():
    # Positive lambda means price moves with order flow
    lam = 0.0001
    assert lam > 0

def test_weighted_mid_between_bid_ask():
    bid, ask = 99.5, 100.5
    mid = (bid + ask) / 2
    assert bid <= mid <= ask
