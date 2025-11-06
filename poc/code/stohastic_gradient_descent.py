import jax
import typing


def stohastic_gradient_descent_step(
    W: jax.Array,
    X: jax.Array,
    Y: jax.Array,
    gradient_of_objective_function: typing.Callable,
    step_size: float = 0.1,
):
    return W - step_size * gradient_of_objective_function(W, X, Y)


def get_stohastic_gradient_descent_trace(
    W: jax.Array,
    X: jax.Array,
    Y: jax.Array,
    gradient_of_objective_function: typing.Callable,
    step_size: float = 0.1,
    number_of_steps: int = 10,
):
    W_trace = [W]
    for _ in range(number_of_steps):
        W_next = stohastic_gradient_descent_step(
            W=W,
            X=X,
            Y=Y,
            gradient_of_objective_function=gradient_of_objective_function,
            step_size=step_size,
        )
        W_trace.append(W_next)
        W = W_next

    return jax.numpy.stack(W_trace, axis=0)
