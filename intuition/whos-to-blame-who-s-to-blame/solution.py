from functools import reduce
def effect(paths):
    # paths: every route from the input to the output,
    #        each a list of its stages' rates, in order
    # return how much the output moves per 1 unit of nudge at the input
    print(paths)
    num_routes = len(paths)
    total_nudge = 0
    for route in paths:
        rates = reduce(lambda x, y : x * y, route)
        total_nudge += rates
    return total_nudge

    
