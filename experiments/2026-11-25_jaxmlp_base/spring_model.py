"""任务 1 的基本形式 + 全局参数样例:E = ½·k·|x0 − x1|²(两原子,非周期),k 是全局参数,默认 100。"""


class Spring:
    name = "spring"
    globals = ["k"]
    globals_default = [100.0]

    def type_index(self, symbols):
        return [0 for _ in symbols]

    def energy(self, pos, box, g):
        import jax.numpy as jnp
        d = pos[0] - pos[1]
        return 0.5 * g[0] * jnp.sum(d * d)


def load(config, symbols):
    if len(symbols) != 2:
        raise ValueError("spring: exactly two atoms")
    return Spring()
