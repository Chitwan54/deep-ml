def area_change(matrix):
    import numpy as np
    # matrix: [[a, b], [c, d]]; the across arrow lands on [a, c],
    # the up arrow on [b, d]
    # return how many times areas get bigger (negative if flipped over)
    original_area = 1.00
    matrix_numpy = np.array(matrix)
    across_vec = matrix_numpy[ : , 0]
    up_vec = matrix_numpy[ : , 1]

    stretched_area = np.cross(across_vec, up_vec)

    return stretched_area / original_area
