def typical_person(salaries):
    # salaries: one number per person in the room, in thousands
    # return the salary of a typical person
    import numpy as np 
    return np.quantile(salaries, 0.5)
