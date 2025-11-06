import jax


def linear_regression_loss(W: jax.Array, X: jax.Array, Y: jax.Array):
    norm_of_differences = jax.numpy.linalg.norm(X @ W - Y, axis=-1)
    l2_loss = jax.numpy.pow(norm_of_differences, 2)
    return l2_loss.mean(axis=-1)


def fourth_power_power_regression_loss(W: jax.Array, X: jax.Array, Y: jax.Array):
    norm_of_differences = jax.numpy.linalg.norm(X @ W - Y, axis=-1)
    l2_loss = jax.numpy.pow(norm_of_differences, 4)
    return l2_loss.mean(axis=-1)


def rosenbrock_regression_loss(W: jax.Array, X: jax.Array, Y: jax.Array):
    residuals = jax.numpy.linalg.norm(X @ W - Y, axis=-1)
    x_i = residuals[..., :-1]
    x_ip1 = residuals[..., 1:]
    rosen = 100.0 * (x_ip1 - x_i**2) ** 2 + (1.0 - x_i) ** 2
    return rosen.mean(axis=-1)
