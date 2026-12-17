import itertools
import random
import numpy as np
import os
import csv

AA = "ACDEFGHIKLMNPQRSTVWY-"

def build_seq(template: str, mut: dict, num: int, ratio: float = 0.0,
              seed: int | None = None) -> list[str]:
    """ 构建突变序列 """
    assert 0.0 <= ratio <= 1.0, f"ratio={ratio} 超出 [0, 1]"
    rng = random.Random(seed)
    L = len(template)
    n_rand = round(ratio * L)

    plan = []
    for pos, dist in mut.items():
        i = int(pos) - 1
        assert 0 <= i < L, f"位置 {pos} 超出长度 {L}"
        assert abs(sum(dist.values()) - 1) < 1e-9, f"位置 {pos} 概率和必须为 1"
        plan.append((i, list(dist.items())))

    out = []
    for _ in range(num):
        s = list(template)
        for i in rng.sample(range(L), n_rand):
            s[i] = rng.choice([a for a in AA if a != s[i]])
        for i, opts in plan:
            x, acc = rng.random(), 0.0
            for res, p in opts:
                acc += p
                if x < acc:
                    s[i] = rng.choice(AA) if res == "o" else res
                    break
        out.append("".join(s))
    return out

def single_cat_label(seqs, pos, mutmap, seed=None):
    """ 构建单突变分类标签，seqs = ["seq,"]，mutmap = {"residue":category}，返回 [label,] """
    rng = random.Random(seed)
    pos = int(pos)
    def one(s):
        r = s[pos - 1]
        return mutmap[r] if r in mutmap else rng.randint(0, 1)
    if isinstance(seqs, str):
        return one(seqs)
    return [one(s) for s in seqs]

def multi_cat_label(seqs, pos, mutmap, seed=None):
    """ 构建多突变分类标签 """
    rng = random.Random(seed)
    idx = tuple(int(p) - 1 for p in pos)
    assert idx, "pos 不能为空"
    for key in mutmap:
        assert len(key) == len(idx), f"键 {key!r} 长度与 pos={len(idx)} 不一致"
    exact = {k: v for k, v in mutmap.items() if "_" not in k}
    wild = [(k, v) for k, v in mutmap.items() if "_" in k]
    def one(s):
        combo = "".join(s[i] for i in idx)
        if combo in exact:
            return exact[combo]
        for pat, v in wild:
            if all(p == "_" or p == c for p, c in zip(pat, combo)):
                return v
        return rng.randint(0, 1)
    return [one(s) for s in seqs]

def _combo_groups(seqs, pos, labels):
    """ 按突变位点的氨基酸组合分组，返回数据集的 {"combo":list(label of combo)} """
    groups = {}
    for s, y in zip(seqs, labels):
        combo = "".join(s[int(p) - 1] for p in pos)
        groups.setdefault(combo, []).append(float(y))
    return groups

def _get_var(arr):
    if arr.size < 2:
        return float("nan")
    return float(arr.var(ddof=1))

def empirical_combo_stats(seqs, pos, labels):
    """ 统计每个氨基酸组合的样本均值与样本方差，返回数据集的 {“combo":{"mean":mean_value, "variance": variance_value}} """
    groups = _combo_groups(seqs, pos, labels)
    stats = {}
    for combo, ys in sorted(groups.items()):
        arr = np.asarray(ys, dtype=float)
        stats[combo] = {
            "mean": float(arr.mean()),
            "variance": _get_var(arr),
        }
    return stats

_combo_stats = empirical_combo_stats     # 函数别名，兼容旧代码

def _position_value(mapping, pos):
    """ 按位置编号读取 mapping """
    if pos in mapping:
        return mapping[pos]
    for key in mapping:
        if int(key) == int(pos):
            return mapping[key]
    raise KeyError(f"位置 {pos} 不在映射中")

def _combos_from_supports(supports, pos):
    """ 为所有位点构建笛卡尔积，计算所有氨基酸组合，返回 ["combo",] """
    order = {a: i for i, a in enumerate(AA)}
    choices = []
    for p in pos:
        residues = set(supports[p])
        choices.append(sorted(residues, key=lambda a: (order.get(a, len(AA)), a)))
    return ["".join(c) for c in itertools.product(*choices)]

def possible_combos(mut, pos=None):
    """ 枚举氨基酸组合，返回 (pos, combos)：
    pos: 位点构成的 ["pos"]
    combos: 氨基酸组合构成的 ["combo",]
    """
    if pos is None:
        pos = sorted(mut, key=int)
    else:
        pos = list(pos)
    supports = {}
    for p in pos:
        dist = _position_value(mut, p)
        residues = set()
        for r, prob in dist.items():
            if prob <= 0:
                continue
            if r == "o":
                residues.update(AA)
            else:
                residues.add(r)
        supports[p] = residues
    return pos, _combos_from_supports(supports, pos)

def _label_mut_combos(mut, pos):
    """ 未提供 seq_mut 时，仅用标签特征图中的显式残基枚举组合 """
    supports = {p: [r for r in _position_value(mut, p) if r != "o"] for p in pos}
    return _combos_from_supports(supports, pos)

def _feature_moments(mut, pos, combo, std, noise_std):
    """ 给定氨基酸组合，计算各突变位点特征的理论期望和方差 """
    mean = []
    variance = []
    for p, r in zip(pos, combo):
        m = mut[p]
        if r in m:
            mean.append(float(m[r]))
            variance.append(float(std) ** 2)
        else:
            mean.append(0.0)
            variance.append(float(noise_std) ** 2)
    return np.asarray(mean, dtype=float), np.asarray(variance, dtype=float)

def multi_linear_label(seqs, mut, weight, bias, seed=None, std=0.1, noise_std=0.5):
    """ 构建多突变回归标签，使用单个线性层生成 """
    rng = random.Random(seed)
    seqs = [seqs] if isinstance(seqs, str) else seqs
    pos = sorted(mut, key=int)
    w = [float(v) for v in weight]
    assert len(w) == len(pos), f"weight 长度应为 {len(pos)}，实际 {len(w)}"
    def feature(s, p):
        r = s[int(p) - 1]
        m = mut[p]
        return float(m[r]) + rng.gauss(0.0, std) if r in m else rng.gauss(0.0, noise_std)
    out = []
    for s in seqs:
        x = [feature(s, p) for p in pos]
        out.append(sum(wj * xj for wj, xj in zip(w, x)) + bias)
    return out, empirical_combo_stats(seqs, pos, out)

_ACTS = {
    "relu": lambda z: np.maximum(z, 0.0),
    "tanh": np.tanh,
    "sigmoid": lambda z: 1.0 / (1.0 + np.exp(-z)),
    "gelu": lambda z: 0.5 * z * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (z + 0.044715 * z**3))),
    "silu": lambda z: z / (1.0 + np.exp(-z)),
    "identity": lambda z: z,
}

def _resolve_act(f2):
    if f2 is None:
        return _ACTS["identity"]
    if isinstance(f2, str):
        name = f2.lower()
        assert name in _ACTS, f"未知激活函数 {f2!r}，可选 {list(_ACTS)}"
        return _ACTS[name]
    return f2

def multi_mlp_label(seqs, mut, f1weight, f1bias, f2, f3weight, f3bias,
                    seed=None, std=0.1, noise_std=0.5):
    """ 构建多突变回归标签，使用 MLP 生成 """
    rng = random.Random(seed)
    seqs = [seqs] if isinstance(seqs, str) else list(seqs)
    pos = sorted(mut, key=int)
    def feature(s, p):
        r = s[int(p) - 1]
        m = mut[p]
        return float(m[r])+rng.gauss(0.0, std) if r in m else rng.gauss(0.0, noise_std)
    if not seqs:
        return [], {}

    W1 = np.atleast_2d(np.asarray(f1weight, dtype=float))
    b1 = np.asarray(f1bias, dtype=float).reshape(-1)
    W3 = np.asarray(f3weight, dtype=float).reshape(-1)
    b3 = float(f3bias)

    assert W1.shape[1] == len(pos), f"f1weight 第二维应为 {len(pos)}，实际 {W1.shape[1]}"
    assert b1.shape[0] == W1.shape[0], f"f1bias 长度应为 {W1.shape[0]}"
    assert W3.shape[0] == W1.shape[0], f"f3weight 长度应为 {W1.shape[0]}"

    act = _resolve_act(f2)

    X = np.array([[feature(s, p) for p in pos] for s in seqs], dtype=float)
    y = act(X @ W1.T + b1) @ W3 + b3
    out = y.tolist()
    return out, empirical_combo_stats(seqs, pos, out)

def theoretical_linear_stats(mut, weight, bias, std=0.1, noise_std=0.5,
                             seq_mut=None, combos=None):
    """
    计算每个氨基酸组合下线性回归标签的理论期望与方差
    我们更推荐至少同时传入 mut: 标签特征图 和 seq_mut: 序列构造的分布图，以使用 seq_mut 构建 combo 集
    """
    pos = sorted(mut, key=int)
    if combos is None:
        if seq_mut is None:
            combos = _label_mut_combos(mut, pos)
        else:
            _, combos = possible_combos(seq_mut, pos)
    else:
        combos = list(combos)
    for combo in combos:
        assert len(combo) == len(pos), f"组合 {combo!r} 长度与位点数 {len(pos)} 不一致"

    w = np.asarray([float(v) for v in weight], dtype=float)
    assert len(w) == len(pos), f"weight 长度应为 {len(pos)}，实际 {len(w)}"
    stats = {}
    cache = {}
    for combo in combos:
        mu_x, var_x = _feature_moments(mut, pos, combo, std, noise_std)
        key = tuple((float(a), float(b)) for a, b in zip(mu_x, var_x))
        if key not in cache:
            cache[key] = {
                "mean": float(np.dot(w, mu_x) + bias),
                "variance": float(np.dot(w * w, var_x)),
            }
        stats[combo] = dict(cache[key])
    return stats

def _mlp_moments(mu_x, var_x, W1, b1, W3, b3, act, quad_points):
    """ 使用 Gauss-Hermite 近似高斯积分计算 MLP 输出的条件均值与方差 """
    mu_z = W1 @ mu_x + b1
    cov_z = (W1 * var_x) @ W1.T

    nodes, weights = np.polynomial.hermite.hermgauss(int(quad_points))
    weights = weights / np.sqrt(np.pi)
    u = np.sqrt(2.0) * nodes

    H = mu_z.shape[0]
    e = np.empty(H, dtype=float)
    e2 = np.empty(H, dtype=float)
    for k in range(H):
        sd = np.sqrt(max(float(cov_z[k, k]), 0.0))
        az = act(mu_z[k] + sd * u)
        e[k] = float(np.sum(weights * az))
        e2[k] = float(np.sum(weights * az * az))

    cov_act = np.diag(np.maximum(e2 - e * e, 0.0))
    ww = weights[:, None] * weights[None, :]
    for k in range(H):
        for l in range(k):
            c = float(cov_z[k, l])
            if c == 0.0:
                continue
            S = np.array([[cov_z[k, k], c], [c, cov_z[l, l]]], dtype=float)
            vals, vecs = np.linalg.eigh(S)
            A = vecs * np.sqrt(np.maximum(vals, 0.0))
            zk = mu_z[k] + A[0, 0] * u[:, None] + A[0, 1] * u[None, :]
            zl = mu_z[l] + A[1, 0] * u[:, None] + A[1, 1] * u[None, :]
            prod = float(np.sum(ww * act(zk) * act(zl)))
            cv = prod - e[k] * e[l]
            cov_act[k, l] = cv
            cov_act[l, k] = cv

    mean = float(b3 + np.dot(W3, e))
    variance = float(W3 @ cov_act @ W3)
    return mean, variance

def theoretical_mlp_stats(mut, f1weight, f1bias, f2, f3weight, f3bias,
                          std=0.1, noise_std=0.5, quad_points=128,
                          seq_mut=None, combos=None):
    """
    理论计算每个氨基酸组合下 MLP 回归标签的期望与方差
    我们更推荐同时传入 mut: 标签特征图 和 seq_mut: 序列构造的分布图，以使用 seq_mut 构建 combo 集
    """
    pos = sorted(mut, key=int)
    if combos is None:
        if seq_mut is None:
            combos = _label_mut_combos(mut, pos)
        else:
            _, combos = possible_combos(seq_mut, pos)
    else:
        combos = list(combos)
    for combo in combos:
        assert len(combo) == len(pos), f"组合 {combo!r} 长度与位点数 {len(pos)} 不一致"

    W1 = np.atleast_2d(np.asarray(f1weight, dtype=float))
    b1 = np.asarray(f1bias, dtype=float).reshape(-1)
    W3 = np.asarray(f3weight, dtype=float).reshape(-1)
    b3 = float(f3bias)
    assert W1.shape[1] == len(pos), f"f1weight 第二维应为 {len(pos)}，实际 {W1.shape[1]}"
    assert b1.shape[0] == W1.shape[0], f"f1bias 长度应为 {W1.shape[0]}"
    assert W3.shape[0] == W1.shape[0], f"f3weight 长度应为 {W1.shape[0]}"
    assert int(quad_points) >= 2, "quad_points 必须不小于 2"

    act = _resolve_act(f2)
    identity = f2 is None or (isinstance(f2, str) and f2.lower() == "identity")

    stats = {}
    cache = {}
    for combo in combos:
        mu_x, var_x = _feature_moments(mut, pos, combo, std, noise_std)
        key = tuple((float(a), float(b)) for a, b in zip(mu_x, var_x))
        if key not in cache:
            if identity:
                mu_z = W1 @ mu_x + b1
                cov_z = (W1 * var_x) @ W1.T
                mean = float(b3 + W3 @ mu_z)
                variance = float(W3 @ cov_z @ W3)
            else:
                mean, variance = _mlp_moments(mu_x, var_x, W1, b1, W3, b3, act, quad_points)
            cache[key] = {"mean": mean, "variance": max(variance, 0.0)}
        stats[combo] = dict(cache[key])
    return stats

def compare_combo_stats(seqs, labels, theoretical, pos):
    """ 对每个观测到的氨基酸组合对比理论期望/方差与样本均值/方差 """
    groups = _combo_groups(seqs, pos, labels)
    rows = {}
    for combo, ys in sorted(groups.items()):
        t = theoretical.get(combo)
        if t is None:
            continue
        arr = np.asarray(ys, dtype=float)
        emp_mean = float(arr.mean())
        emp_var = _get_var(arr)
        rows[combo] = {
            "n": len(ys),
            "theoretical_mean": float(t["mean"]),
            "theoretical_variance": float(t["variance"]),
            "empirical_mean": emp_mean,
            "empirical_variance": emp_var,
            "mean_error": emp_mean - float(t["mean"]),
            "variance_error": emp_var - float(t["variance"]),
        }
    return rows

def verify_chebyshev(seqs, labels, theoretical, pos, kmax=100):
    """
    按组合验证 Chebyshev 不等式，
    返回
    per_combo:{combo:{k:{statistical result of the combo by k}}}
    overall:{k:{all statistical results by k}}
    """
    groups = _combo_groups(seqs, pos, labels)
    ks = [float(k) for k in range(2,kmax+2)]
    assert ks and all(k > 0 for k in ks), "ks 必须为正数"
    per_combo = {}
    overall_counts = {k: [0, 0] for k in ks}  # violations, n
    for combo, ys in sorted(groups.items()):
        t = theoretical.get(combo)
        if t is None:
            continue
        mu = float(t["mean"])
        var = float(t["variance"])
        if var <= 0:
            continue
        sd = np.sqrt(var)
        n = len(ys)
        row = {}
        for k in ks:
            threshold = k * sd
            violations = sum(1 for y in ys if abs(y - mu) >= threshold)
            bound = 1.0 / (k * k)
            row[k] = {
                "n": n,
                "violations": violations,
                "rate": violations / n,
                "bound": bound,
                "satisfied": violations / n <= bound,
            }
            overall_counts[k][0] += violations
            overall_counts[k][1] += n
        per_combo[combo] = row
    overall = {}
    for k in ks:
        violations, n = overall_counts[k]
        bound = 1.0 / (k * k)
        overall[k] = {
            "n": n,
            "violations": violations,
            "rate": violations / n if n else None,
            "bound": bound,
            "satisfied": (violations / n <= bound) if n else None,
        }
    return {"per_combo": per_combo, "overall": overall}

def verify_lln(seqs, labels, theoretical, pos, sample_sizes=None):
    """
    按组合验证大数定律
    每个组合按其在数据中出现的顺序取前 n 个样本计算均值，sizes = [n,]，可以近似 n 趋于 +00
    """
    groups = _combo_groups(seqs, pos, labels)
    valid = [len(ys) for combo, ys in groups.items() if combo in theoretical]
    max_n = max(valid, default=0)
    if sample_sizes is None:
        sizes = []
        n = 1
        while n <= max_n:
            sizes.append(n)
            n *= 2
    else:
        sizes = sorted({int(n) for n in sample_sizes if int(n) > 0})

    per_combo = {}
    for combo, ys in sorted(groups.items()):
        if combo not in theoretical:
            continue
        mu = float(theoretical[combo]["mean"])
        rows = {}
        for n in sizes:
            if n > len(ys):
                continue
            sample_mean = float(np.mean(ys[:n]))
            rows[n] = {
                "n": n,
                "sample_mean": sample_mean,
                "theoretical_mean": mu,
                "abs_error": abs(sample_mean - mu),
            }
        per_combo[combo] = rows

    overall = {}
    for n in sizes:
        errors = [per_combo[c][n]["abs_error"] for c in per_combo if n in per_combo[c]]
        if errors:
            overall[n] = {
                "n_combos": len(errors),
                "mean_abs_error": float(np.mean(errors)),
                "max_abs_error": float(np.max(errors)),
            }
    return {"per_combo": per_combo, "overall": overall}

def save_csv(path, sequences, scat, mcat, lin, mlp):
    """ 将序列与标签生成 csv """
    cols = [sequences, scat, mcat, lin, mlp]
    n = len(sequences)
    assert all(len(c) == n for c in cols), f"各列长度必须一致：{[len(c) for c in cols]}"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sequence", "labelScat", "labelMcat", "labelLin", "labelMlp"])
        w.writerows(zip(*cols))
    return path

if __name__ == "__main__":
    template = "MRRILSVLLENESGALSRVIGLFSQRGYNIESLTVAPTDDPTLSRMTIQTVGDEKVLEQIEKQLHKLVDVLRVSELGQGAHVEREIMLVKIQASGYGRDEVKRNTEIFRGQIIDVTPSLYTVQLAGTSGKLDAFLASIRDVAKIVEVARSGVVGLSRGDKIMR"
    path = "./data/10k_complex_1215.csv"
    seed = 42
    build_mut = {
        "1": {"G": 0.3, "L": 0.6, "o": 0.1},          # 单突变分类 与 多突变 MLP 回归
        "5": {"L": 0.5, "T": 0.3, "o": 0.2},          # 多突变分类
        "6": {"S": 0.6, "V": 0.3, "o": 0.1},          # 多突变分类
        "17": {"R": 0.5, "-": 0.3, "o": 0.2},         # 多突变线性回归
        "34": {"F": 0.3, "P": 0.4, "G": 0.2, "o": 0.1},  # 无标签突变
        "77": {"W": 0.2, "Y": 0.3, "D": 0.4, "o": 0.1},  # 多突变线性回归
        "91": {"A": 0.6, "V": 0.4},                   # 多突变线性回归
        "129": {"L": 0.3, "Q": 0.3, "H": 0.3, "o": 0.1},  # 多突变 MLP 回归
        "153": {"N": 0.6, "M": 0.3, "o": 0.1},        # 多突变 MLP 回归
    }
    sequences = build_seq(template,
                          mut=build_mut,
                          num=10000,
                          ratio=0.3,
                          seed=seed
                          )
    l1 = single_cat_label(sequences,
                          pos=1,
                          mutmap={"G":0, "L":1},
                          seed=seed,
                          )
    l2 = multi_cat_label(sequences,
                         pos=(5,6),
                         mutmap={"LS":0, "LV":1, "T_":1},
                         seed=seed
                         )
    lin_mut = {
        "17": {"R": 0.7, "-": -0.8},
        "77": {"W": 0.5, "Y": 0.4, "D": -0.6},
        "91": {"A": 0.3, "V": 0.9},
    }
    lin_weight = [0.6, 1.1, 0.8]
    lin_bias = 0.1
    lin_std = 0.08
    lin_noise_std = 0.2
    l3, l3_stats = multi_linear_label(sequences,
                            mut=lin_mut,
                            weight=lin_weight,
                            bias=lin_bias,
                            std=lin_std,
                            noise_std=lin_noise_std,
                            seed=seed,
                            )
    l3_theory = theoretical_linear_stats(lin_mut, lin_weight, lin_bias,
                                         std=lin_std, noise_std=lin_noise_std,
                                         seq_mut=build_mut)

    mlp_mut = {
        "1": {"G": 0.9, "L": -0.6},
        "129": {"L": 0.1, "Q": 1.0, "H": -0.4},
        "153": {"N": 0.8, "M": 0.2},
    }
    mlp_f1weight = [[1.0, 0.2, -0.8], [0.1, 1.2, 0.6]]
    mlp_f1bias = [-0.2, 0.3]
    mlp_f3weight = [2.0, 0.8]
    mlp_f3bias = 0.1
    mlp_std = 0.08
    mlp_noise_std = 0.2
    l4, l4_stats = multi_mlp_label(sequences,
                         mut=mlp_mut,
                         f1weight=mlp_f1weight,
                         f1bias=mlp_f1bias,
                         f2="relu",
                         f3weight=mlp_f3weight,
                         f3bias=mlp_f3bias,
                         std=mlp_std,
                         noise_std=mlp_noise_std,
                         seed=seed,
                         )
    l4_theory = theoretical_mlp_stats(mlp_mut, mlp_f1weight, mlp_f1bias, "relu",
                                      mlp_f3weight, mlp_f3bias,
                                      std=mlp_std, noise_std=mlp_noise_std,
                                      seq_mut=build_mut)

    save_csv(path, sequences, l1, l2, l3, l4)

    lin_pos = sorted(lin_mut, key=int)
    mlp_pos = sorted(mlp_mut, key=int)
    lin_compare = compare_combo_stats(sequences, l3, l3_theory, lin_pos)
    mlp_compare = compare_combo_stats(sequences, l4, l4_theory, mlp_pos)
    lin_cheb = verify_chebyshev(sequences, l3, l3_theory, lin_pos)
    mlp_cheb = verify_chebyshev(sequences, l4, l4_theory, mlp_pos)
    lin_lln = verify_lln(sequences, l3, l3_theory, lin_pos)
    mlp_lln = verify_lln(sequences, l4, l4_theory, mlp_pos)

    print(f"labelLin: 理论组合数={len(l3_theory)}，观测组合数={len(l3_stats)}")
    print("labelLin 理论/样本对比均值最大绝对误差:",
          max(abs(row["mean_error"]) for row in lin_compare.values()))
    print("labelLin Chebyshev 汇总:", lin_cheb["overall"])
    print("labelLin 大数定律逐样本量误差汇总:", lin_lln["overall"])
    print(f"labelMlp: 理论组合数={len(l4_theory)}，观测组合数={len(l4_stats)}")
    print("labelMlp 理论/样本对比均值最大绝对误差:",
          max(abs(row["mean_error"]) for row in mlp_compare.values()))
    print("labelMlp Chebyshev 汇总:", mlp_cheb["overall"])
    print("labelMlp 大数定律逐样本量误差汇总:", mlp_lln["overall"])

    import AnalysisFigure as af
    fig_dir = "./results/figures"
    lin_combos = _label_mut_combos(lin_mut, lin_pos)
    mlp_combos = _label_mut_combos(mlp_mut, mlp_pos)
    af.plot_combo_boxplots(
        sequences, l3, lin_pos,
        combos=lin_combos,
        path=[
            os.path.join(fig_dir, "boxplot_labelLin.pdf"),
            os.path.join(fig_dir, "boxplot_labelLin.png"),
        ],
    )
    af.plot_combo_boxplots(
        sequences, l4, mlp_pos,
        combos=mlp_combos,
        path=[
            os.path.join(fig_dir, "boxplot_labelMlp.pdf"),
            os.path.join(fig_dir, "boxplot_labelMlp.png"),
        ],
    )
    af.plot_combo_mean_variance(
        sequences, l3, l3_theory, lin_pos,
        combos=lin_combos,
        path=[
            os.path.join(fig_dir, "mean_variance_labelLin.pdf"),
            os.path.join(fig_dir, "mean_variance_labelLin.png"),
        ],
    )
    af.plot_combo_mean_variance(
        sequences, l4, l4_theory, mlp_pos,
        combos=mlp_combos,
        path=[
            os.path.join(fig_dir, "mean_variance_labelMlp.pdf"),
            os.path.join(fig_dir, "mean_variance_labelMlp.png"),
        ],
    )
    af.plot_chebyshev_curves(
        sequences, l3, l3_theory, lin_pos,
        combos=lin_combos,
        path=[
            os.path.join(fig_dir, "chebyshev_labelLin.pdf"),
            os.path.join(fig_dir, "chebyshev_labelLin.png"),
        ],
    )
    af.plot_chebyshev_curves(
        sequences, l4, l4_theory, mlp_pos,
        combos=mlp_combos,
        path=[
            os.path.join(fig_dir, "chebyshev_labelMlp.pdf"),
            os.path.join(fig_dir, "chebyshev_labelMlp.png"),
        ],
    )
    af.plot_lln_curves(
        {"labelLin": lin_lln},
        path=[
            os.path.join(fig_dir, "lln_labelLin.pdf"),
            os.path.join(fig_dir, "lln_labelLin.png"),
        ],
    )
    af.plot_lln_curves(
        {"labelMlp": mlp_lln},
        path=[
            os.path.join(fig_dir, "lln_labelMlp.pdf"),
            os.path.join(fig_dir, "lln_labelMlp.png"),
        ],
    )
