import jax
import typing
import ott.geometry
import ott.solvers
from functools import partial


@partial(jax.jit, static_argnames=["axis", "keepdims"])
def standard_scale(array: jax.Array, axis: int = 0, keepdims: bool = False):
    array_mean = jax.numpy.mean(array, axis=axis, keepdims=keepdims)
    array_std = jax.numpy.std(array, axis=axis, keepdims=keepdims) + 1e-5
    return (array - array_mean) / array_std, array_mean, array_std


@jax.jit
def pullback_zero(primal_array: jax.Array, dual_array: jax.Array):
    primal_array_scaled, primal_array_mean, primal_array_std = standard_scale(
        primal_array, axis=0
    )
    dual_array_scaled, dual_array_mean, dual_array_std = standard_scale(
        dual_array, axis=0, keepdims=True
    )

    point_cloud = ott.geometry.pointcloud.PointCloud(
        dual_array_scaled.squeeze(-1), primal_array_scaled.squeeze(-1), epsilon=1.0
    )
    epsilon = point_cloud.epsilon
    solution = ott.solvers.linear.solve(point_cloud)
    dual_potentials = solution.to_dual_potentials(epsilon=epsilon)
    batched_flatten_scaled_pullback = dual_potentials.transport(
        (-dual_array_mean / dual_array_std).squeeze(-1)
    )
    batched_scaled_pullback = jax.numpy.expand_dims(batched_flatten_scaled_pullback, -1)
    batched_pullback = (batched_scaled_pullback * primal_array_std) + primal_array_mean
    return batched_pullback.squeeze(0)


def entropic_dual_descent_step(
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
    result = pullback_zero(W_batch, W_batch_dual)

    return result


def get_entropic_dual_descent_trace(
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
        key, entropic_step_key = jax.random.split(key)
        W_next = entropic_dual_descent_step(
            W=W,
            X=X,
            Y=Y,
            pushforward_operator=gradient_of_objective_function,
            key=entropic_step_key,
            sample_size=sample_size,
            step_size=step_size,
        )
        W_trace.append(W_next)
        W = W_next

    return jax.numpy.stack(W_trace, axis=0)
