def shadow(arrow, direction):
    # arrow, direction: [across, up], e.g. [3, 4] and [1, 0]
    # return how far the arrow's shadow reaches along the direction
    # (negative if it falls backward)
    
    # Shadow is nothing but the projection of the vector on the given direction
    import numpy as np 

    u_vec = np.array(arrow)
    v_vec = np.array(direction)

    return np.dot(u_vec, v_vec) / np.linalg.norm(v_vec)
