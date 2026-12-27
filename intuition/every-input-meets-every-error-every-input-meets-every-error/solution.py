import numpy as np

def weight_grad(x, err):
    # x: each track's level, [drums, bass, vocals] (a numpy array)
    # err: how far off each speaker is, [left, right] (a numpy array): its loudness minus
    #      what it should be (too loud is positive), also how fast the loss grows as it gets louder
    # return each knob's blame, how much the loss grows per unit you turn it up:
    #        a table with one row per speaker and one column per track
    return err.reshape(-1, 1) @ x.reshape(1, -1)
