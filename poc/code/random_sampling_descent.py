import jax
import typing


@jax.jit
def pullback_zero(primal_array: jax.Array, dual_array: jax.Array):
    distances_to_zero = jax.numpy.linalg.norm(dual_array.squeeze(-1), axis=-1)
    closest_point = jax.numpy.argmin(distances_to_zero)
    return primal_array[closest_point]


def random_sampling_descent_step(
    W: jax.Array,
    X: jax.Array,
    Y: jax.Array,
    pushforward_operator: typing.Callable,
    key: jax._src.prng.PRNGKeyArray,
    sample_size: int = 16,
    step_size: float = 0.1,
):
    W_batch_key, key = jax.random.split(key)
    noise_scale = (
        min(jax.numpy.linalg.norm(pushforward_operator(W, X, Y)), 1) * step_size
    )
    W_batch = W + jax.random.normal(W_batch_key, (sample_size, *W.shape)) * noise_scale
    W_batch_dual = pushforward_operator(W_batch, X, Y)
    return pullback_zero(W_batch, W_batch_dual)


def get_random_sampling_descent_trace(
    W: jax.Array,
    X: jax.Array,
    Y: jax.Array,
    gradient_of_objective_function: typing.Callable,
    key: jax._src.prng.PRNGKeyArray,
    number_of_steps: int = 10,
    sample_size: int = 16,
    step_size: float = 0.1,
):
    W_trace = [W]
    for _ in range(number_of_steps):
        key, random_sampling_step_key = jax.random.split(key)
        W_next = random_sampling_descent_step(
            W=W,
            X=X,
            Y=Y,
            pushforward_operator=gradient_of_objective_function,
            key=random_sampling_step_key,
            sample_size=sample_size,
            step_size=step_size,
        )
        W_trace.append(W_next)
        W = W_next

    return jax.numpy.stack(W_trace, axis=0)
