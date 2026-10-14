"""PhysExecBench critic (dev set pi0.5 x LIBERO-PRO): hierarchical quality + latency score per episode, from recorded simulator state.

Decomposition (automatic, from the task BDDL goal + instruction):
  subaction      = one goal predicate (one object / fixture); an "open" step the instruction asks for but the goal omits is added
                   (libero_goal 3: "open the top drawer and put the bowl inside" has only In(bowl, top_region)).
  sub-subaction  = In / On (obj, target): grasp & lift obj, then place obj (push tasks: one "push" step);
                   Open / Close / TurnOn / TurnOff: one step.
Weights: subactions share 100 equally; sub-subactions share their subaction's weight equally.
Quality q in [0, 1] per sub-subaction: 1 if achieved, else completion fraction
  lift : max over steps of (object height gain / 2 cm) while held (gripper closed, object within 12 cm of the end effector)
  place: 1 - d_final / d_0 (object to target site / object), final state
  joint: (q_final - q_0) / (q_target - q_0), q_target = the end of the goal range nearest the start (drawer close: 1 - x / x_0)
  A successful episode has q = 1 everywhere.
Latency per sub-subaction: policy time in its segment = calls in the segment x per-call latency of their tier (call bank: 10 steps
  49.2 ms, 1 step 28.8 ms) + detector time in the segment. Segments are cut at the completion steps of the sub-subactions in the
  order they complete; an unfinished one gets the tail of the episode. r = reference / candidate, reference = median segment time of
  the released policy on that (task, sub-subaction) over its successful pilot episodes. Latency fraction = r / (r + 1) (0.5 at parity).
Score per sub-subaction = weight x q x (W_Q + W_L x r / (r + 1)), W_Q = W_L = 0.5 (latency counts only in proportion to quality).
The released policy scores 75 on an episode it completes at reference speed. SR is reported next to the score; the score does not
replace it in the accept rule.
Usage (LIBERO venv): python critic.py [run ...] (default: pilot switch_det) -> v1/critic_examples.json, the site's example
episodes only."""
import glob, json, os, pathlib, re, sys
import numpy as np

R = "/home/hcai/workspace/wenkun/libero_pi05"; RES = f"{R}/results/devset/pi05_liberopro"; V = f"{R}/devset/pi05_liberopro/v1"
C_HI, C_LO = 49.2, 28.8  # ms per call, call bank (10 steps / 1 step)
W_Q, W_L = 0.5, 0.5
LIFT, NEAR = 0.02, 0.12


def nice(n):
    return " ".join(w for w in n.split("_") if not w.isdigit() and w not in ("region", "contain", "akita", "main", "table"))


def decompose(e, language):
    """-> list of subactions: {"name", "pred", "subs": [{"kind", "name", ...}]} (pred evaluated with env._eval_predicate)."""
    goals = [list(g) for g in e.parsed_problem["goal_state"]]
    subs = []
    has_open = any(g[0] == "open" for g in goals)
    if "open" in language.split() and not has_open:  # instruction asks to open a fixture the goal leaves implicit
        for g in goals:
            n = g[-1]
            if n in e.object_sites_dict and list(getattr(e.object_sites_dict[n], "joints", []) or []):
                subs.append({"name": f"open {nice(n)}", "pred": ["open", n], "subs": [{"kind": "joint", "op": "open", "target": n, "name": f"open {nice(n)}"}]})
                break
    push = language.startswith("push")
    for g in goals:
        op = g[0]
        if op in ("in", "on"):
            o, t = g[1], g[2]; w = "in" if op == "in" else "on"
            ss = ([{"kind": "place", "obj": o, "target": t, "name": f"push {nice(o)} to {nice(t)}"}] if push else
                  [{"kind": "lift", "obj": o, "name": f"grasp & lift {nice(o)}"},
                   {"kind": "place", "obj": o, "target": t, "name": f"place {nice(o)} {w} {nice(t)}"}])
            subs.append({"name": f"{nice(o)} {w} {nice(t)}", "pred": g, "subs": ss})
        elif op in ("open", "close", "turnon", "turnoff"):
            verb = {"open": "open", "close": "close", "turnon": "turn on", "turnoff": "turn off"}[op]
            subs.append({"name": f"{verb} {nice(g[1])}", "pred": g, "subs": [{"kind": "joint", "op": op, "target": g[1], "name": f"{verb} {nice(g[1])}"}]})
        else:
            subs.append({"name": " ".join(g), "pred": g, "subs": [{"kind": "pred", "name": " ".join(g)}]})
    return subs


def joint_info(e, n, op):
    if n in e.object_sites_dict:
        so = e.object_sites_dict[n]; joints = list(so.joints); obj = e.get_object(so.parent_name)
    else:
        obj = e.fixtures_dict[n]; joints = list(obj.joints)
    rng = obj.object_properties["articulation"]["default_" + {"open": "open", "close": "close", "turnon": "turnon", "turnoff": "turnoff"}[op] + "_ranges"]
    return joints[0], rng


def target_pos_fn(e, t):
    if t in e.obj_body_id:
        bid = e.obj_body_id[t]; return lambda: e.sim.data.body_xpos[bid].copy()
    so = e.object_sites_dict[t]; par = getattr(so, "parent_name", None); sid = None
    for cand in (t, f"{par}_{t}" if par else None):
        if cand is None: continue
        try: sid = e.sim.model.site_name2id(cand); break
        except Exception: pass
    if sid is None: raise KeyError(t)
    return lambda: e.sim.data.site_xpos[sid].copy()


def replay(e, z, subs):
    """Per step: predicate truth per subaction, object / target positions, joint values."""
    sim = z["sim"]; T = len(sim)
    objs = sorted({s["obj"] for sa in subs for s in sa["subs"] if "obj" in s})
    tpos = {s["target"]: target_pos_fn(e, s["target"]) for sa in subs for s in sa["subs"] if s["kind"] == "place"}
    jn = {(s["target"], s["op"]): joint_info(e, s["target"], s["op"]) for sa in subs for s in sa["subs"] if s["kind"] == "joint"}
    P = np.zeros((len(subs), T), bool); OP = {o: np.zeros((T, 3)) for o in objs}; TP = {t: np.zeros((T, 3)) for t in tpos}
    J = {k: np.zeros(T) for k in jn}
    for i in range(T):
        e.sim.set_state_from_flattened(sim[i]); e.sim.forward()
        for k, sa in enumerate(subs): P[k, i] = bool(e._eval_predicate(sa["pred"]))
        for o in objs: OP[o][i] = e.sim.data.body_xpos[e.obj_body_id[o]]
        for t, f in tpos.items(): TP[t][i] = f()
        for k, (j, _) in jn.items(): J[k][i] = e.sim.data.get_joint_qpos(j)
    return P, OP, TP, J, jn


def held_steps(z, OP, o):
    eef = z["low/robot0_eef_pos"]; grip = z["act"][:, 6] > 0
    return grip & (np.linalg.norm(OP[o] - eef, axis=1) < NEAR)


def score_episode(z, subs, P, OP, TP, J, jn, success):
    T = len(z["sim"]); items = []
    for k, sa in enumerate(subs):
        stays = P[k] & np.flip(np.cumprod(np.flip(P[k]))).astype(bool)  # true from here to the last recorded step
        done_pred = success or bool(P[k, -1])
        t_pred = int(np.argmax(stays)) if stays.any() else (T if success else None)
        for s in sa["subs"]:
            it = {"sub": sa["name"], "name": s["name"], "w": 100.0 / len(subs) / len(sa["subs"])}
            if s["kind"] == "lift":
                o = s["obj"]; dz = OP[o][:, 2] - OP[o][0, 2]; h = held_steps(z, OP, o)
                prog = np.where(h, np.clip(dz / LIFT, 0, 1), 0.0)
                q = 1.0 if done_pred else float(prog.max())
                hit = np.nonzero(prog >= 1)[0]
                tc = int(hit[0]) if len(hit) else (t_pred if done_pred else None)
            elif s["kind"] == "place":
                o, t = s["obj"], s["target"]; d = np.linalg.norm(OP[o] - TP[t], axis=1)
                q = 1.0 if done_pred else float(np.clip(1 - d[-1] / max(d[0], 1e-6), 0, 1))
                tc = t_pred if done_pred else None
            elif s["kind"] == "joint":
                q0, qs = J[(s["target"], s["op"])][0], J[(s["target"], s["op"])]; rng = jn[(s["target"], s["op"])][1]
                tgt = min(rng, key=lambda v: abs(v - q0))
                if done_pred: q = 1.0
                elif abs(tgt - q0) < 1e-9: q = 0.0
                else: q = float(np.clip((qs[-1] - q0) / (tgt - q0), 0, 1))
                tc = t_pred if done_pred else None
                if s["op"] == "open" and P[k].any():  # an opened drawer may be partly pushed back while used: first opening counts
                    q, tc = 1.0, int(np.argmax(P[k]))
            else:
                q = 1.0 if done_pred else 0.0; tc = t_pred if done_pred else None
            it["q"] = q; it["t_done"] = tc; items.append(it)
    # segments by completion order
    done = sorted([(it["t_done"], i) for i, it in enumerate(items) if it["t_done"] is not None])
    prev = 0; bounds = {}
    for tc, i in done:
        tc = min(max(tc, prev), T - 1); bounds[i] = (prev, tc + 1); prev = tc + 1  # completion at the last step: empty tail
    for i, it in enumerate(items):
        if i not in bounds: bounds[i] = (prev, T)
    ct = z["call_t"]; hi = z["call_hi"] if "call_hi" in z.files else np.ones(len(ct), bool)
    det = z["det_cum_ms"] if "det_cum_ms" in z.files else np.zeros(T)
    t0 = int(z["t"][0])  # call_t uses env time (includes the wait steps); recorded steps start at t0
    cstep = np.asarray(ct) - t0
    for i, it in enumerate(items):
        a, b = bounds[i]; m = (cstep >= a) & (cstep < b)
        it["seg"] = [int(a), int(b)]
        it["calls_hi"] = int((m & hi).sum()); it["calls_lo"] = int((m & ~hi).sum())
        it["det_ms"] = float(det[min(b, T) - 1] - (det[min(a, T) - 1] if a > 0 else 0.0)) if T else 0.0
        it["cost_ms"] = it["calls_hi"] * C_HI + it["calls_lo"] * C_LO + it["det_ms"]
    return items


def card(e, z, subs, run):
    succ = bool(z["success"]); P, OP, TP, J, jn = replay(e, z, subs)
    items = score_episode(z, subs, P, OP, TP, J, jn, succ)
    hi = z["call_hi"] if "call_hi" in z.files else np.ones(len(z["call_t"]), bool)
    return {"run": run, "success": succ, "steps": int(len(z["sim"])), "calls": int(len(z["call_t"])), "calls_hi": int(hi.sum()),
            "det_ms": float(z["det_cum_ms"][-1]) if "det_cum_ms" in z.files else 0.0, "items": items}


def finish(c, ref):
    tot = qp = lp = 0.0
    for it in c["items"]:
        rf = ref.get(it["name"]); it["ref_ms"] = rf
        if rf is None: lf, rr = 0.5, None
        elif it["cost_ms"] <= 0: lf, rr = 1.0, None
        else: rr = rf / it["cost_ms"]; lf = rr / (rr + 1)
        it["r"] = None if rr is None else round(rr, 3); it["lat_frac"] = round(lf, 4)
        it["q_pts"] = it["w"] * it["q"] * W_Q; it["l_pts"] = it["w"] * it["q"] * W_L * lf; it["score"] = it["q_pts"] + it["l_pts"]
        qp += it["q_pts"]; lp += it["l_pts"]; tot += it["score"]
    c["score"], c["quality_pts"], c["latency_pts"] = round(tot, 2), round(qp, 2), round(lp, 2)
    c["policy_s"] = round((c["calls_hi"] * C_HI + (c["calls"] - c["calls_hi"]) * C_LO + c["det_ms"]) / 1000, 3)
    return c


def run_examples(runs):
    """Score only the site's example episodes (v1/score_examples.json) for each run; latency reference = median segment time of the
    released policy over its successful pilot episodes of the same task (those episodes are replayed for the reference only)."""
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    BD = benchmark.get_benchmark_dict(); EX = json.load(open(f"{V}/score_examples.json"))["examples"]; out = []
    rec = lambda run, su, tid, demo: (glob.glob(f"{RES}/{run}/{su}_*/rec/{su}_t{tid:02d}_{demo}.npz") or [None])[0]
    for ex in EX:
        su, tid = ex["suite"], ex["task_id"]; task = BD[su]().get_task(tid)
        bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=32, camera_widths=32); env.seed(0); env.reset(); e = env.env
        subs = decompose(e, task.language); ref = {}
        for f in sorted(glob.glob(f"{RES}/pilot/{su}_*/rec/{su}_t{tid:02d}_*.npz")):
            z = np.load(f)
            if not bool(z["success"]): continue
            try: c = card(e, z, subs, "pilot")
            except Exception as err: print("ref skip", f, err, flush=True); continue
            for it in c["items"]: ref.setdefault(it["name"], []).append(it["cost_ms"])
        ref = {k: float(np.median(v)) for k, v in ref.items()}
        cards = {}
        for run in runs:
            f = rec(run, su, tid, ex["demo"])
            if f: cards[run] = finish(card(e, np.load(f), subs, run), ref)
        out.append({"suite": su, "task_id": tid, "demo": ex["demo"], "language": task.language,
                    "subactions": [{"name": sa["name"], "subs": [s["name"] for s in sa["subs"]]} for sa in subs],
                    "ref_ms": ref, "cards": cards})
        env.close(); print(su, tid, ex["demo"], {r: (c["success"], c["score"]) for r, c in cards.items()}, flush=True)
    json.dump(out, open(f"{V}/critic_examples.json", "w"), indent=1)


if __name__ == "__main__":
    run_examples(sys.argv[1:] or ["pilot", "switch_det"])
