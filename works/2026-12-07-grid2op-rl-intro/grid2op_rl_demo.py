"""Grid2Op 拓扑操作入门演示：什么都不做 / 贪心拓扑 / 表格 Q 学习
依赖：grid2op + lightsim2grid（只用 grid2op 自带的 l2rpn_case14_sandbox 测试算例，不下载数据）
运行：python grid2op_rl_demo.py
"""
import warnings; warnings.filterwarnings("ignore")
import sys, time, random
from collections import defaultdict, Counter
import numpy as np
import grid2op
from lightsim2grid import LightSimBackend

SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 0.9  # 热稳定限值缩到 90%，人为制造过载压力
DANGER = 0.95      # 最大负载率 rho 超过它才"出手"
SEED = 0
random.seed(SEED); np.random.seed(SEED)

env = grid2op.make("l2rpn_case14_sandbox", test=True, backend=LightSimBackend())
env.seed(SEED); env.reset()
TH = env.get_thermal_limit() * SCALE
DN = env.action_space({})
TOPO = env.action_space.get_all_unitary_topologies_set(env.action_space)
print(f"算例: {env.n_sub} 个变电站 / {env.n_line} 条线路, 场景 {len(env.chronics_handler.real_data.subpaths)} 个, 每个 {env.chronics_handler.max_timestep()} 步(5 min)")
print(f"单变电站拓扑动作 {len(TOPO)} 个; 热稳定限值 x{SCALE}; 过载容忍 {env.parameters.NB_TIMESTEP_OVERFLOW_ALLOWED} 步")

def start(ep, skip=0):
    env.set_id(ep); obs = env.reset(); env.set_thermal_limit(TH)
    if skip: env.fast_forward_chronics(skip); obs = env.get_obs()
    return obs

def reconnect(obs):
    """线路被保护断开且冷却结束后自动重合，返回动作或 None"""
    for l in np.where(~obs.line_status & (obs.time_before_cooldown_line == 0))[0]:
        a = env.action_space({"set_line_status": [(int(l), 1)]})
        o, _, d, _ = obs.simulate(a)
        if not d: return a
    return None

def best_of(obs, cands):
    best, br = DN, np.inf
    for a in cands:
        o, _, d, _ = obs.simulate(a)
        if d: continue
        r = o.rho.max()
        if r < br: best, br = a, r
    return best, br

def run(policy, ep, skip=0, cap=None, train=False):
    obs = start(ep, skip); n = 0; done = False; acts = 0
    while not done:
        a = policy(obs, train); acts += a is not DN
        obs, _, done, info = env.step(a); n += 1
        if cap and n >= cap: break
    return n, acts

def do_nothing(obs, train=False): return DN

def greedy(obs, train=False):
    if obs.rho.max() < DANGER: return reconnect(obs) or DN
    return best_of(obs, [DN] + TOPO)[0]

# ---------- 表格 Q 学习：状态 = (最重载线路, rho 档位), 动作 = 贪心常用的 K 个拓扑动作 + 不动 ----------
print("\n[1] 用贪心在训练场景(0,1)上收集常用动作…")
use = Counter()
def greedy_log(obs, train=False):
    a = greedy(obs)
    if obs.rho.max() >= DANGER: use[TOPO.index(a) if a is not DN else -1] += 1
    return a
for ep in (0, 1): run(greedy_log, ep)
K = 12
CAND = [DN] + [TOPO[i] for i, _ in use.most_common() if i >= 0][:K]
print(f"    危险时刻 {sum(use.values())} 次, 候选动作 {len(CAND)-1} 个 + 不动")

def state(obs):
    r = obs.rho.max(); return (int(obs.rho.argmax()), 0 if r < 1.0 else 1 if r < 1.1 else 2)

eps, alpha, gamma = 0.3, 0.3, 0.9
def q_train_episode(Q, ep, skip):
    global eps
    obs = start(ep, skip); done = False; n = 0
    while not done and n < 300:
        if obs.rho.max() < DANGER:
            obs, _, done, _ = env.step(reconnect(obs) or DN); n += 1; continue
        s = state(obs)
        k = random.randrange(len(CAND)) if random.random() < eps else int(Q[s].argmax())
        obs, _, done, info = env.step(CAND[k]); n += 1
        # 奖励：存活 +1，越过 DANGER 的负载率扣分，失稳 -50
        rew = -50.0 if done and n < env.chronics_handler.max_timestep() - skip else 1.0 - 5 * max(0.0, obs.rho.max() - DANGER)
        nxt = 0.0 if done else (Q[state(obs)].max() if obs.rho.max() >= DANGER else 1.0 / (1 - gamma) * 0.5)
        Q[s][k] += alpha * (rew + gamma * nxt - Q[s][k])
    return n

NEP = 150
def train_q(seed):
    global eps
    random.seed(seed); env.seed(seed)
    Q = defaultdict(lambda: np.zeros(len(CAND))); t = time.time()
    for it in range(NEP):
        eps = max(0.05, 0.3 * (1 - it / (0.8 * NEP)))
        q_train_episode(Q, it % 2, 0 if random.random() < 0.3 else random.randrange(0, 270))
    print(f"    种子 {seed}: 训练 {NEP} 集, 用时 {time.time()-t:.0f} s, 访问状态 {len(Q)} 个")
    return Q

def make_q_agent(Q):
    def q_agent(obs, train=False):
        if obs.rho.max() < DANGER: return reconnect(obs) or DN
        s = state(obs)
        return CAND[int(Q[s].argmax())] if s in Q else DN
    return q_agent

print("[2] 表格 Q 学习训练（场景 0/1，随机起点，单集至多 300 步），3 个随机种子…")
QS = [train_q(sd) for sd in (0, 1, 2)]

print("\n[3] 评估：每个场景从头跑到结束或失稳（满分 = 场景总步数）")
T = env.chronics_handler.max_timestep()
rows = []
for name, pol in [("什么都不做", do_nothing), ("不做+线路自动重合", lambda o, t=False: reconnect(o) or DN),
                  ("贪心拓扑(模拟全部178个)", greedy), ] + [(f"表格Q学习 种子{i}", make_q_agent(Q)) for i, Q in enumerate(QS)]:
    t = time.time(); res = [run(pol, ep) for ep in range(3)]
    rows.append((name, res, time.time() - t))
print(f"{'策略':<22}{'场景0':>10}{'场景1':>10}{'场景2(未训练)':>14}{'动作次数':>10}{'用时s':>8}")
for name, res, dt in rows:
    print(f"{name:<22}" + "".join(f"{n:>10}" if i < 2 else f"{n:>14}" for i, (n, _) in enumerate(res)) + f"{sum(a for _, a in res):>10}{dt:>8.1f}")
print(f"(满分 {T} 步 = {T*5/60:.0f} h)")
