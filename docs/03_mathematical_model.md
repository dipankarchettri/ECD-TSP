# 03 — Mathematical Model

This is the chapter your examiners will read most carefully. Everything here should
appear in your thesis essentially verbatim.

---

## 3.1 Notation

**Sets**

| Symbol | Meaning |
|---|---|
| `C` | Customers, `|C| = n` |
| `F` | Charging stations |
| `F'` | Station copies (duplicated nodes, §01.4) |
| `V = {0} ∪ C ∪ F' ∪ {n+1}` | All nodes; `0` depot-out, `n+1` depot-in |
| `A = {(i,j) : i,j ∈ V, i ≠ j}` | Arcs |
| `K` | Vehicles |
| `P_f` | Tariff periods at station `f` |
| `B` | Breakpoints of the piecewise-linear charging curve |

**Parameters**

| Symbol | Unit | Meaning |
|---|---|---|
| `d_ij` | m | Road distance (from OSRM) |
| `τ_ij` | s | Free-flow travel time |
| `e_ij` | kWh | Energy consumed on arc — see §3.4 |
| `q_i` | kg | Demand of customer `i` |
| `s_i` | s | Service time |
| `[a_i, b_i]` | s | Time window |
| `Q` | kWh | Nameplate battery capacity |
| `σ_min, σ_max` | – | SoC operating band, e.g. 0.10 / 0.90 |
| `Ψ` | kg | Payload capacity |
| `g_f` | kW | Rated charging power at station `f` |
| `ρ_{f,p}` | ₹/kWh | Energy price at station `f` in tariff period `p` |
| `[α_p, ω_p]` | s | Tariff period boundaries |
| `c^d, c^e, c^t, c^v, c^b` | – | Cost coefficients: distance, energy, time, vehicle, battery |
| `T` | s | Horizon length |

**Decision variables (master problem)**

| Symbol | Domain | Meaning |
|---|---|---|
| `x_ijk` | {0,1} | Vehicle `k` traverses arc `(i,j)` |
| `y_i` | ℝ≥0 | SoC (kWh) on **arrival** at node `i` |
| `y'_i` | ℝ≥0 | SoC on **departure** from node `i` |
| `u_i` | ℝ≥0 | Remaining payload on arrival at `i` |
| `t_i` | ℝ≥0 | Service start time at node `i` |
| `Δ_i` | ℝ≥0 | Charging duration at node `i` (0 if `i ∉ F'`) |
| `z_i` | ℝ≥0 | Energy purchased at node `i` |
| `θ_{i,p}` | {0,1} | Charging at `i` occurs in tariff period `p` |

---

## 3.2 Master MILP (for the exact baseline only)

You will **not** solve this at scale — it's your ground-truth comparison on instances
with ≤ 15 customers, using Gurobi's free academic licence or CBC/HiGHS.

**Objective**

```
min  c^d · Σ_{(i,j)∈A} Σ_{k∈K} d_ij · x_ijk                       (distance)
   + c^e · Σ_{i∈F'} Σ_{p∈P_f(i)} ρ_{i,p} · z_{i,p}                (energy purchase)
   + c^t · ( t_{n+1} − t_0 )                                       (duration)
   + c^v · Σ_{k∈K} Σ_{j∈V} x_{0jk}                                 (fleet size)
   + c^b · Σ_{i∈F'} z_i                                            (degradation proxy)
```

**Routing constraints**

```
(1)  Σ_{k∈K} Σ_{j∈V\{i}} x_ijk = 1                      ∀ i ∈ C
(2)  Σ_{k∈K} Σ_{j∈V\{i}} x_ijk ≤ 1                      ∀ i ∈ F'
(3)  Σ_{j∈V} x_jik − Σ_{j∈V} x_ijk = 0                  ∀ i ∈ C ∪ F', ∀ k
(4)  Σ_{j∈V} x_{0jk} ≤ 1                                ∀ k
(5)  Σ_{i∈V} x_{i,n+1,k} = Σ_{j∈V} x_{0jk}              ∀ k
```

**Payload**

```
(6)  u_j ≤ u_i − q_i·x_ijk + Ψ·(1 − x_ijk)              ∀ (i,j) ∈ A, ∀ k
(7)  0 ≤ u_i ≤ Ψ                                        ∀ i ∈ V
```

**Time (big-M linearisation of the sequencing implication)**

```
(8)  t_j ≥ t_i + s_i + Δ_i + τ_ij − M_ij·(1 − Σ_k x_ijk)     ∀ (i,j) ∈ A
(9)  a_i ≤ t_i ≤ b_i                                          ∀ i ∈ V
```
Tighten `M_ij = max(0, b_i + s_i + Δ^max_i + τ_ij − a_j)`. Do **not** use `M = 10^6`;
big-M laziness is why student MILPs never close the gap.

**Energy**

```
(10) y_j ≤ y'_i − e_ij + Q·(1 − Σ_k x_ijk)              ∀ (i,j) ∈ A
(11) y_j ≥ y'_i − e_ij − Q·(1 − Σ_k x_ijk)              ∀ (i,j) ∈ A
(12) y'_i = y_i + z_i                                    ∀ i ∈ F'
(13) y'_i = y_i                                          ∀ i ∈ C ∪ {0}
(14) σ_min·Q ≤ y_i, y'_i ≤ σ_max·Q                       ∀ i ∈ V
(15) y_0 = y'_0 = σ_init·Q
(16) y_{n+1} ≥ σ_end·Q
```

Constraints (10)–(11) together are an equality when the arc is used, an unrestricted
band otherwise. Writing them as two inequalities is the standard trick.

**Charging duration** — linear case:
```
(17) Δ_i = z_i / g_i                                     ∀ i ∈ F'
```
Nonlinear (piecewise-linear concave) case: see §3.5.

**Tariff selection**
```
(18) Σ_{p∈P} θ_{i,p} = 1                                 ∀ i ∈ F'
(19) α_p·θ_{i,p} ≤ t_i ≤ ω_p + M(1 − θ_{i,p})            ∀ i ∈ F', p ∈ P
(20) z_{i,p} ≤ σ_max·Q · θ_{i,p} ;  z_i = Σ_p z_{i,p}
```

---

## 3.3 The LP sub-problem — the heart of your L2 layer

**Fix** a route `R = (v_0=0, v_1, …, v_m, v_{m+1}=n+1)` with a known station subset
`S ⊆ R`. All `x` variables vanish. What remains is:

```
minimise    Σ_{s∈S} ρ_s · z_s  +  c^t · t_{m+1}  +  c^b · Σ_{s∈S} z_s
                              +  M_pen · Σ_i (ε⁺_i + ε⁻_i + ζ_i)
```

subject to, for `i = 0 … m`:

```
LP1   y_{i+1}  = y'_i − e_{v_i,v_{i+1}}                     (SoC propagation)
LP2   y'_i     = y_i + z_i          for v_i ∈ S
      y'_i     = y_i                otherwise
LP3   Δ_i      = z_i / g_{v_i}      for v_i ∈ S ;  Δ_i = 0 otherwise
LP4   t_{i+1} ≥ t_i + s_{v_i} + Δ_i + τ_{v_i,v_{i+1}}
LP5   t_i + ε⁺_i ≥ a_{v_i}          (early arrival → wait, free)
      t_i − ε⁻_i ≤ b_{v_i}          (late arrival → penalised slack)
LP6   σ_min·Q − ζ_i ≤ y_i ≤ σ_max·Q
LP7   z_i ≥ 0,  ε⁺_i, ε⁻_i, ζ_i ≥ 0
LP8   y_0 = SoC_init ,  y_{m+1} ≥ σ_end·Q − ζ_{m+1}
```

### Why this is genuinely an LP

Every constraint is affine in `(y, y', z, t, Δ, ε, ζ)`. The only things that could break
linearity are (a) the charging-rate curve and (b) the tariff period, and §3.5 / §3.6
handle both.

### Why the elastic slacks matter

`ζ_i` measures **how many kWh short** the vehicle is at node `i`; `ε⁻_i` measures
**how many seconds late** it is. Without them the LP is simply infeasible on a bad route
and the GA learns nothing. With them, every route gets a finite cost and the GA sees a
smooth landscape. Set `M_pen` adaptively (§04.6).

### The duals you want

Let `λ_i` be the dual of `LP6`'s lower bound at node `i`. Interpretation:

> `λ_i` = reduction in total cost per additional kWh available at node `i`.

Nodes with large `|λ_i|` are exactly where inserting a charging station pays. Extract
these from HiGHS and feed them to the GA's station-insertion operator (§04.7).

Similarly, the dual of `LP4` gives the marginal value of a second of slack in the
schedule — useful for deciding whether to charge at a slow-but-cheap station.

---

## 3.4 Energy model — the physics

The literature almost universally uses `e_ij = r · d_ij` with `r ≈ 0.125–0.2 kWh/km`.
You can do better with free data, and this is your RQ3.

For an arc of length `d` (m), average speed `v` (m/s), gradient angle `θ`, vehicle mass
`m = m_curb + m_payload` (kg):

**Tractive force**
```
F_roll  = m · g · C_r · cos θ
F_grade = m · g · sin θ
F_aero  = ½ · ρ_air · A_f · C_d · v²
F_total = F_roll + F_grade + F_aero
```

**Energy at the wheels** `E_wheel = F_total · d` (J)

**Energy at the battery**
```
if F_total ≥ 0:   E_batt = E_wheel / (η_dt · η_inv)          (traction)
else:             E_batt = E_wheel · η_regen · η_dt · η_inv  (regeneration, negative)
```

**Auxiliary + HVAC load**
```
E_aux = (P_aux + P_hvac(T_amb)) · (d / v)
```
with a simple, defensible HVAC model:
```
P_hvac(T) = κ · |T − T_comfort|      κ ≈ 0.12 kW/°C, T_comfort = 22 °C
```

**Total** `e_ij = (E_batt + E_aux) / 3.6×10⁶` kWh

**Recommended parameter values** (light commercial EV, e.g. a Tata Ace EV / Mahindra
Zeo class vehicle — cite a manufacturer spec sheet in your thesis):

| Parameter | Value |
|---|---|
| `m_curb` | 1600 kg |
| `Ψ` payload | 600 kg |
| `C_r` rolling resistance | 0.010 |
| `C_d` drag coefficient | 0.36 |
| `A_f` frontal area | 3.2 m² |
| `ρ_air` | 1.225 kg/m³ |
| `η_dt` drivetrain | 0.90 |
| `η_inv` inverter | 0.95 |
| `η_regen` | 0.60 |
| `P_aux` | 0.5 kW |
| `Q` | 25 kWh |

**Two things to guard against:**

1. **Regeneration must not exceed a physical cap.** Clamp `E_batt ≥ −0.25 · E_wheel_up`
   over the route, or a long downhill will "generate" absurd energy and your solver will
   exploit it. Always clamp per-arc regen to a fraction of capacity.
2. **Payload changes along the route**, so `e_ij` is *route-dependent*. This breaks the
   assumption that arc energy is a static matrix entry. Two options:
   - **(a) Simple, defensible:** compute `e_ij` at average payload (half-loaded) and
     treat as static. State the approximation.
   - **(b) Rigorous:** define `e_ij(u) = e⁰_ij + γ_ij · u` where `u` is payload — still
     *linear in payload*, so the LP stays an LP if you also carry `u` as a variable.
     Do this if you have time; it's a nice touch.

---

## 3.5 Nonlinear charging — and a trap worth knowing about

Real charging follows CC-CV: power is roughly constant until ~60–80% SoC, then decays.
So **energy delivered as a function of time is concave**, and charging *time* as a
function of SoC level, `Φ(s)`, is **convex** and increasing.

The charging duration at a station is

```
Δ_i = Φ(y_i + z_i) − Φ(y_i)
```

### The trap

It is tempting — and several write-ups do this — to argue that convexity of `Φ` keeps
the model an LP via an epigraph formulation. **It does not.** A difference of two convex
functions is not convex. Concretely, with `Φ(x) = x²`:

```
Δ(y, z) = (y + z)² − y² = 2yz + z²      Hessian [[0, 2], [2, 2]] — indefinite
```

Any inequality-only relaxation is exploitable. Whichever way you orient the constraints,
the solver can assert that the energy *already* in the battery sits on the slow tail of
the curve, so the next kWh is fast or free — and it will drive `Δ_i → 0`. If you write
this model and it reports charging times shorter than the linear model, that is the bug,
not a discovery.

### The fix: SOS2, and it's cheap

Represent `Φ` **exactly** with the standard SOS2 λ-formulation, applied at two points per
charging stop (arrival SoC and departure SoC). For breakpoints `(ŝ_b, Φ̂_b)`, `b ∈ B`:

```
Σ_b λ^arr_b = 1,           Σ_b λ^arr_b · ŝ_b = y_i,        τ^arr_i = Σ_b λ^arr_b · Φ̂_b
Σ_b λ^dep_b = 1,           Σ_b λ^dep_b · ŝ_b = y_i + z_i,  τ^dep_i = Σ_b λ^dep_b · Φ̂_b
Δ_i = τ^dep_i − τ^arr_i
```
with SOS2 adjacency enforced by binaries `u_b`:
```
Σ_b u_b = 1 ,   λ_0 ≤ u_0 ,   λ_b ≤ u_{b−1} + u_b ,   λ_{|B|−1} ≤ u_{|B|−2}
```

**Cost:** with 4 breakpoints, `2·4 = 8` continuous and `2·3 = 6` binary variables *per
charging stop*. A route with 3 stops needs 18 binaries. Measured on the reference
implementation (21-node route, HiGHS): **3.5 ms as a pure LP, 21 ms as this MILP.**
Entirely practical as the T2 tier of the evaluation cascade (§02.4).

**Trade-off to state:** MILPs have no dual prices. So use the linear-power LP inside the
GA loop when you want the `λ_i` values that steer station insertion (§04.7), and the SOS2
MILP on elites and final solutions when you want exact charging times.

### Calibrating the curve

Define `Φ̂` relative to the *rated* power. If your breakpoints are
`(0,0), (0.40, 0.60), (0.70, 0.85), (1.0, 1.0)` in normalised (time, SoC), then the full
charge time must be scaled by a **tail factor** of 1.5 for the first (constant-current)
segment to run at exactly the rated `g_f`:

```
T_full = (Q / g_f) · 1.5
```

Skip this and your "nonlinear" model charges *faster* than the charger physically can,
which is a silent and embarrassing error. Sanity check: the CC-CV model must always
report a longer charging time than the constant-power model for the same kWh delivered
when charging into the tail.

## 3.6 Time-of-use tariffs: the honest complication

If price depends on *when* you charge, and *when* depends on charging durations which
are variables, then `ρ` is a function of a decision variable. That's bilinear — not an
LP.

Three ways out, in increasing order of rigour:

| Option | Method | LP? | Recommend |
|---|---|---|---|
| **O1** | Constant price per station | Yes | Use for benchmark instances |
| **O2** | **Fixed-point iteration**: solve LP with prices fixed by current arrival estimate → recompute arrival times → update prices → repeat until stable (typically 2–4 iterations) | Yes (repeated) | **Use this.** Cheap, converges, easy to defend as a heuristic |
| **O3** | Add `θ_{i,p}` binaries → a tiny MILP with `|S|·|P|` binaries (typically < 20) | No, MILP | Use for the final solution and the exact baseline |

Implement O2 as the default and O3 behind a flag. Then run an experiment showing the
gap between them — that's a free half-page of results and demonstrates you understood
the issue rather than papered over it.

**Report the iteration behaviour.** If O2 cycles (price flips back and forth), damp it:
accept the new arrival time as `t ← (1−ω)·t_old + ω·t_new` with `ω = 0.5`, and cap at 5
iterations.

---

## 3.7 Dynamic re-optimisation model

At event time `t_e`, define for each vehicle `k`:

- `E_k` — executed nodes (immutable)
- `H_k` — committed nodes: those with `t_i ≤ t_e + Δ_commit` (the **freeze horizon**)
- `P_k` — planned nodes, free to change

The re-optimisation problem is the master MILP restricted to:

- Vehicles in the **scope set** `S` (chosen by the policy — see §05.4)
- Customers in `⋃_{k∈S} P_k ∪ {new requests}`
- Initial conditions per vehicle: position = last node of `E_k ∪ H_k`, SoC and time taken
  from the state manager

plus a **stability term** in the objective:

```
+ κ_stab · Σ_{i ∈ C_replan} 1[ vehicle(i) ≠ vehicle_prev(i) ]
+ κ_seq  · Σ_{i ∈ C_replan} | pos(i) − pos_prev(i) |
```

Sweep `κ_stab ∈ {0, 10, 100, ∞}` — at `∞` you get pure insertion repair, at `0` pure
cost minimisation. The trade-off curve between cost and churn is one of your best
figures.
