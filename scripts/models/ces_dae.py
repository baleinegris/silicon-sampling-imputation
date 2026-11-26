"""
Masked denoising autoencoder (DAE) for survey imputation, plus greedy item
selection, for comparing real and silicon (LLM-generated) survey data.

Workflow
--------
1. Describe every variable once in a shared `schema` (list of `Var`).
2. Wrap each dataset (real CES, silicon CES) in `SurveyData` with that schema.
3. Split each by respondent/persona into train / selection / test.
4. Train one model per dataset with identical hyperparameters (`train_dae`).
5. Run `greedy_select` on each model to get the top-K questions.
6. Evaluate both selected sets on the REAL model + REAL test data (`compare`).

Run `python ces_dae.py` for a demo on simulated data.
Requires: numpy, pandas, torch
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------- schema

@dataclass
class Var:
    name: str
    kind: str                       # "cat" (binary/ordinal/nominal) or "cont" (0-100 sliders)
    n_cat: int = 0                  # cat only: codes must already be 0..n_cat-1
    block: str | None = None        # battery name; a block is masked and selected as one unit
    always_observed: bool = False   # demographics / persona-conditioning variables


class SurveyData:
    """One dataset (real or silicon) encoded against the shared schema.

    Missing cells (structural skips, item nonresponse, "don't know" if you code
    it as missing) should be NaN. They are never used as inputs or targets.
    """

    def __init__(self, df: pd.DataFrame, schema: list[Var], weights=None, groups=None):
        self.schema = schema
        self.V = len(schema)
        X = np.full((len(df), self.V), np.nan, dtype=np.float32)
        self.cont_stats = {}
        for i, v in enumerate(schema):
            col = pd.to_numeric(df[v.name], errors="coerce").to_numpy(dtype=np.float64)
            if v.kind == "cont":
                mu, sd = np.nanmean(col), np.nanstd(col) + 1e-8
                self.cont_stats[v.name] = (mu, sd)
                col = (col - mu) / sd
            else:
                ok = ~np.isnan(col)
                if ok.any() and (col[ok].min() < 0 or col[ok].max() >= v.n_cat):
                    raise ValueError(f"{v.name}: codes must be in 0..{v.n_cat - 1}")
            X[:, i] = col
        self.X = torch.tensor(X)

        w = np.ones(len(df)) if weights is None else np.asarray(weights, dtype=float)
        self.w = torch.tensor(w / w.mean(), dtype=torch.float32)
        # groups = persona id for silicon data with several draws per persona,
        # so all draws of one persona land in the same split
        self.groups = np.arange(len(df)) if groups is None else np.asarray(groups)

        # Masking/selection units: each block is one unit, other items their own unit
        units: dict[str, list[int]] = {}
        for i, v in enumerate(schema):
            if not v.always_observed:
                units.setdefault(v.block or v.name, []).append(i)
        self.unit_names = list(units)
        self.units = [units[k] for k in self.unit_names]
        unit_index = np.full(self.V, -1)
        for u, idx in enumerate(self.units):
            unit_index[idx] = u
        self.unit_index = torch.tensor(unit_index)
        self.always = torch.tensor([v.always_observed for v in schema])
        self.is_target = ~self.always

        # Per-variable baseline loss, so every item is on the same scale:
        # weighted marginal entropy for categorical items, 1.0 for standardised
        # continuous items. A normalised loss of 1 = no better than the marginals.
        base = []
        for i, v in enumerate(schema):
            x = self.X[:, i]
            ok = ~torch.isnan(x)
            if v.kind == "cat" and ok.any():
                p = torch.bincount(x[ok].long(), weights=self.w[ok], minlength=v.n_cat)
                p = (p / p.sum()).clamp_min(1e-8)
                base.append(float(-(p * p.log()).sum()))
            else:
                base.append(1.0)
        self.baseline = torch.tensor(base).clamp_min(1e-4)

    def subset(self, rows) -> "SurveyData":
        out = object.__new__(SurveyData)
        out.__dict__.update(self.__dict__)
        rows = torch.as_tensor(rows, dtype=torch.long)
        out.X, out.w, out.groups = self.X[rows], self.w[rows], self.groups[rows.numpy()]
        return out

    def __len__(self):
        return len(self.X)


def group_split(data: SurveyData, fracs=(0.7, 0.15, 0.15), seed=0):
    """Split by group (respondent or persona) into train / selection / test."""
    rng = np.random.default_rng(seed)
    g = np.unique(data.groups)
    rng.shuffle(g)
    cuts = (np.cumsum(fracs[:-1]) * len(g)).astype(int)
    return [data.subset(np.flatnonzero(np.isin(data.groups, part)))
            for part in np.split(g, cuts)]


# ---------------------------------------------------------------------- model

class MaskedDAE(nn.Module):
    """Input: one-hot / standardised values for visible items + a visibility flag
    per item. Output: logits (categorical) or a value (continuous) for every item."""

    def __init__(self, schema: list[Var], hidden=512, depth=3, dropout=0.1):
        super().__init__()
        self.schema = schema
        self.config = {"hidden": hidden, "depth": depth, "dropout": dropout}
        widths = [v.n_cat if v.kind == "cat" else 1 for v in schema]
        self.offsets = [0] + [int(c) for c in np.cumsum(widths)]
        layers, d = [], sum(widths) + len(schema)
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout)]
            d = hidden
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(hidden, sum(widths))

    def forward(self, X, vis):
        parts, flags = [], []
        for i, v in enumerate(self.schema):
            x = X[:, i]
            ok = vis[:, i] & ~torch.isnan(x)
            x0 = torch.where(ok, x, torch.zeros_like(x))
            if v.kind == "cat":
                parts.append(F.one_hot(x0.long(), v.n_cat).float() * ok.unsqueeze(1))
            else:
                parts.append(x0.unsqueeze(1))
            flags.append(ok.float())
        h = torch.cat(parts + [torch.stack(flags, dim=1)], dim=1)
        return self.head(self.body(h))


def sample_vis(data: SurveyData, n: int, gen: torch.Generator):
    """Random visibility pattern. Each row gets its own keep-rate q ~ U(0, 1), so the
    model sees everything from 'demographics only' to 'almost everything asked'.
    Blocks are kept or hidden as a unit; always_observed vars are always visible."""
    q = torch.rand(n, 1, generator=gen)
    keep_unit = torch.rand(n, len(data.units), generator=gen) < q
    keep_var = keep_unit[:, data.unit_index.clamp_min(0)]
    return keep_var | data.always.unsqueeze(0)


def per_var_loss(model, X, w, vis, data: SurveyData):
    """Survey-weighted, baseline-normalised loss for each target item, computed on
    cells that are hidden from the model but were actually answered."""
    out = model(X, vis)
    idx, vals = [], []
    for i, v in enumerate(data.schema):
        if not data.is_target[i]:
            continue
        x = X[:, i]
        tgt = ~vis[:, i] & ~torch.isnan(x)
        if not tgt.any():
            continue
        o = out[tgt, model.offsets[i]:model.offsets[i + 1]]
        if v.kind == "cat":
            l = F.cross_entropy(o, x[tgt].long(), reduction="none")
        else:
            l = (o[:, 0] - x[tgt]) ** 2
        ww = w[tgt]
        vals.append((ww * l).sum() / ww.sum() / float(data.baseline[i]))
        idx.append(i)
    return idx, (torch.stack(vals) if vals else torch.zeros(0, device=X.device))


def train_dae(train: SurveyData, val: SurveyData, hidden=512, depth=3, dropout=0.1,
              lr=1e-3, weight_decay=1e-4, batch_size=256, epochs=200, patience=15,
              seed=0, device="cpu", verbose=True):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = MaskedDAE(train.schema, hidden, depth, dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # fixed validation masks so early stopping isn't chasing mask noise
    val_vis = sample_vis(val, len(val), torch.Generator().manual_seed(seed + 1)).to(device)
    Xv, wv = val.X.to(device), val.w.to(device)

    best, best_state, bad = math.inf, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(train), generator=gen)
        for s in range(0, len(train), batch_size):
            b = perm[s:s + batch_size]
            vis = sample_vis(train, len(b), gen).to(device)
            _, vals = per_var_loss(model, train.X[b].to(device), train.w[b].to(device), vis, train)
            if len(vals) == 0:
                continue
            loss = vals.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            _, vals = per_var_loss(model, Xv, wv, val_vis, val)
            v_loss = vals.mean().item()
        if verbose and ep % 5 == 0:
            print(f"  epoch {ep:3d}  val normalised loss {v_loss:.4f}")
        if v_loss < best - 1e-4:
            best, bad = v_loss, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def save_model(model: MaskedDAE, data: SurveyData, path):
    """Save weights plus everything needed to rebuild the model and encode new
    data the same way (schema, architecture, continuous-variable standardisation)."""
    torch.save({
        "state_dict": model.state_dict(),
        "config": model.config,
        "schema": [asdict(v) for v in model.schema],
        "cont_stats": {k: (float(mu), float(sd)) for k, (mu, sd) in data.cont_stats.items()},
    }, path)


def load_model(path, device="cpu"):
    """Returns (model, cont_stats) as saved by `save_model`."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = MaskedDAE([Var(**v) for v in ckpt["schema"]], **ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["cont_stats"]


# ----------------------------------------------------------------- selection

@torch.no_grad()
def subset_objective(model, data: SurveyData, units, device="cpu") -> float:
    """Mean normalised loss over ALL target items when only `units` (plus the
    always-observed variables) are asked. Asked items count as loss 0, so the
    denominator is the same for every candidate set. 1.0 ≈ marginals only."""
    model.eval()
    asked = torch.zeros(data.V, dtype=torch.bool)
    for u in units:
        asked[data.units[u]] = True
    vis = (data.always | asked).unsqueeze(0).expand(len(data), -1)
    idx, vals = per_var_loss(model, data.X.to(device), data.w.to(device), vis.to(device), data)
    L = torch.full((data.V,), float("nan"))
    if idx:
        L[idx] = vals.cpu()
    L[asked] = 0.0
    return torch.nanmean(L[data.is_target]).item()


def greedy_select(model, data: SurveyData, K: int, cost_per_item=False, device="cpu",
                  verbose=True):
    """Greedy forward selection of K units. With cost_per_item=True, a battery's
    gain is divided by its number of items (gain per question asked)."""
    chosen = []
    current = subset_objective(model, data, [], device)
    path = [("<demographics only>", current)]
    for _ in range(K):
        best_u, best_score, best_obj = None, -math.inf, None
        for u in range(len(data.units)):
            if u in chosen:
                continue
            obj = subset_objective(model, data, chosen + [u], device)
            gain = current - obj
            score = gain / len(data.units[u]) if cost_per_item else gain
            if score > best_score:
                best_u, best_score, best_obj = u, score, obj
        chosen.append(best_u)
        current = best_obj
        path.append((data.unit_names[best_u], best_obj))
        if verbose:
            print(f"  + {data.unit_names[best_u]:<20} objective {best_obj:.4f}")
    return chosen, path


def single_unit_gains(model, data: SurveyData, device="cpu") -> pd.Series:
    """Gain of each unit asked alone (on top of demographics). A full ranking
    vector, useful for Spearman / rank-biased overlap between datasets."""
    base = subset_objective(model, data, [], device)
    return pd.Series({data.unit_names[u]: base - subset_objective(model, data, [u], device)
                      for u in range(len(data.units))}).sort_values(ascending=False)


def compare(model_real, real_test: SurveyData, sel_silicon, sel_real, n_random=50,
            seed=0, device="cpu"):
    """Evaluate both selections on REAL data with the REAL model.
    recovery = share of the real-optimal improvement over demographics-only that
    the silicon-selected set achieves (1.0 = as good as selecting on real data)."""
    K = len(sel_real)
    rng = np.random.default_rng(seed)
    L_demo = subset_objective(model_real, real_test, [], device)
    L_real = subset_objective(model_real, real_test, sel_real, device)
    L_sil = subset_objective(model_real, real_test, sel_silicon, device)
    L_rand = [subset_objective(model_real, real_test,
                               list(rng.choice(len(real_test.units), K, replace=False)), device)
              for _ in range(n_random)]
    names = real_test.unit_names
    return {
        "loss_demographics_only": L_demo,
        "loss_real_selected": L_real,
        "loss_silicon_selected": L_sil,
        "loss_random_mean": float(np.mean(L_rand)),
        "recovery": (L_demo - L_sil) / (L_demo - L_real),
        "jaccard": len(set(sel_real) & set(sel_silicon)) / len(set(sel_real) | set(sel_silicon)),
        "real_set": [names[u] for u in sel_real],
        "silicon_set": [names[u] for u in sel_silicon],
    }


# ------------------------------------------------------------------- demo

def simulate(n, silicon=False, seed=0):
    """Toy survey: 2 demographics, a 5-item thermometer battery, an 8-item issue
    battery and 17 single items, driven by 3 latent dimensions. The 'silicon'
    version is over-coherent: everything loads on dimension 1 with less noise."""
    rng = np.random.default_rng(seed)
    n_items = 30
    load = np.random.default_rng(123).normal(0, 1, (n_items, 3)) * np.array([1.0, 0.8, 0.6])
    if silicon:
        load, noise_sd = load * np.array([1.6, 0.5, 0.3]), 0.5
    else:
        noise_sd = 1.0
    age, region = rng.integers(0, 4, n), rng.integers(0, 5, n)
    f = rng.normal(0, 1, (n, 3))
    f[:, 0] += 0.3 * (age - 1.5) + 0.5 * (region == 4)
    z = f @ load.T + rng.normal(0, noise_sd, (n, n_items))
    z = (z - z.mean(0)) / z.std(0)

    cols = {"age": age.astype(float), "region": region.astype(float)}
    schema = [Var("age", "cat", 4, always_observed=True),
              Var("region", "cat", 5, always_observed=True)]
    for j in range(n_items):
        name = f"q{j:02d}"
        if j < 5:
            cols[name] = np.clip(50 + 25 * z[:, j], 0, 100)
            schema.append(Var(name, "cont", block="thermometers"))
        else:
            k = 5 if j < 20 else 2
            cols[name] = np.digitize(z[:, j], np.quantile(z[:, j], np.arange(1, k) / k)).astype(float)
            schema.append(Var(name, "cat", k, block="issues" if j < 13 else None))
        cols[name][rng.random(n) < 0.05] = np.nan          # 5% item nonresponse
    return schema, pd.DataFrame(cols)


if __name__ == "__main__":
    K = 5
    schema, real_df = simulate(6000, silicon=False, seed=1)
    _, sil_df = simulate(6000, silicon=True, seed=2)
    real = SurveyData(real_df, schema)
    sil = SurveyData(sil_df, schema)
    assert real.unit_names == sil.unit_names

    r_train, r_sel, r_test = group_split(real, seed=0)
    s_train, s_sel, _ = group_split(sil, seed=0)

    print("Training on real data")
    m_real = train_dae(r_train, r_sel, epochs=60)
    print("Training on silicon data")
    m_sil = train_dae(s_train, s_sel, epochs=60)

    print("\nGreedy selection, real")
    sel_real, _ = greedy_select(m_real, r_sel, K)
    print("Greedy selection, silicon")
    sel_sil, _ = greedy_select(m_sil, s_sel, K)

    print("\nEvaluation on held-out real data")
    for k, v in compare(m_real, r_test, sel_sil, sel_real).items():
        print(f"  {k:<24} {v}")

    g_real, g_sil = single_unit_gains(m_real, r_sel), single_unit_gains(m_sil, s_sel)
    print("  spearman (single-unit gains)",
          round(g_real.corr(g_sil.reindex(g_real.index), method="spearman"), 3))
