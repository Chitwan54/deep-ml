def best_slope(xs, ys):
    # xs, ys: the points, point i is (xs[i], ys[i])
    # return the slope of the line y = slope * x that fits them best
    best_slope = 0
    least_error = 1000
    for i in range(1, 1000):
        forecast = [best_slope * x for x in xs]

        grad = 2 * sum([(forecast[i] - ys[i]) * xs[i] for i in range(len(ys))]) / len(xs)

        best_slope = best_slope - 0.01 * grad

    return best_slope


    
