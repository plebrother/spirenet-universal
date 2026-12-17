"""Patch spire/kickstart.py (run from spirenet/py) so that ``ppo.kickstart.teacher`` may be a JSON file
{"REGENT": "/abs/REGENT.pt", "DEFECT": ...}: one frozen teacher per ACTING character.  Idempotent."""
from pathlib import Path

PROF_HELPERS = r"""

# ---- timing of the learner's micro-step (not upstream).  SPIRE_KICK_PROF=1: micro-steps 300-599 are timed with a
# device synchronisation after every section (true cost of each section, run one after the other), micro-steps
# 600-899 without (host time only: what the Python thread spends launching each section); both tables are printed
# once and the timing switches itself off.
_PROF: dict[str, Any] = {"n": 0, "acc": {}, "last_end": None, "on": None}


def kick_prof_begin(devs: tuple[Any, ...]) -> dict[str, Any] | None:
    import os
    import time
    P = _PROF
    if P["on"] is None:
        P["on"] = bool(os.environ.get("SPIRE_KICK_PROF"))
    if not P["on"]:
        return None
    P["n"] += 1
    n = P["n"]
    mode = "sync" if 300 <= n < 600 else "launch" if 600 <= n < 900 else None
    if n in (600, 900):
        m = "sync" if n == 600 else "launch"
        a = P["acc"].get(m, {})
        tot = sum(a.values())
        print(f"[kick-prof {m}] ms per micro-step over 300: total {tot / 0.3:.1f} | "
              + "  ".join(f"{k} {v / 0.3:.1f}" for k, v in a.items()), flush=True)
        if n == 900:
            P["on"] = False
    if mode is None:
        P["last_end"] = None
        return None
    now = time.perf_counter()
    a = P["acc"].setdefault(mode, {})
    if P["last_end"] is not None and P.get("last_mode") == mode:
        a["outside_body"] = a.get("outside_body", 0.0) + now - P["last_end"]
    P["last_mode"] = mode
    if mode == "sync":
        for d in devs:
            if d is not None:
                torch.cuda.synchronize(d)
        t = time.perf_counter()
        a["drain_before"] = a.get("drain_before", 0.0) + t - now
        now = t
    return {"mode": mode, "t": now, "acc": a}


def kick_prof(pk: dict[str, Any] | None, tag: str, dev: Any = None, end: bool = False) -> None:
    if pk is None:
        return
    import time
    if pk["mode"] == "sync" and dev is not None:
        torch.cuda.synchronize(dev)
    now = time.perf_counter()
    pk["acc"][tag] = pk["acc"].get(tag, 0.0) + now - pk["t"]
    pk["t"] = now
    if end:
        _PROF["last_end"] = now
"""

p = Path("spire/kickstart.py"); s = p.read_text(encoding="utf-8")
if "class RoutedTeacher" in s:
    print("already patched"); raise SystemExit(0)
old_head = '''def load_teacher(path: str | Path, tok: "Tokenizer", catalog: "Catalog | None",
                 student: ModelConfig) -> tuple[SpireNet, str]:'''
assert old_head in s
new_block = '''class RoutedTeacher(torch.nn.Module):
    """One frozen teacher per acting character (multi-teacher kickstart; not part of upstream spirenet).

    ``forward(batch)`` runs only the teachers whose character acts in at least one row of the batch
    (``batch["cond"][:, 2]`` = the acting seat's character id) and returns, per row, the outputs of that row's
    teacher.  Rows of a character without a teacher keep ``covered`` False: the learner's kick term must not see
    them, so :func:`load_teacher` refuses a run whose lineups name a character without a teacher (checked by the
    config generator), and the outputs of such rows are those of an arbitrary present teacher.
    Eager only (the ``any()`` test reads the device): the learner runs its teacher outside the captured graph.

    ``device`` (optional): the teachers live on that card instead of the learner's.  ``route`` is set by the learner
    before a micro-batch that holds one acting character (its character id): that teacher alone runs, chosen on the
    host with no device read.  With both, the learner calls :meth:`start` before the student's forward and
    :meth:`finish` after it, so the teacher's forward runs on its card beside the student's.

    ``solo_only``: the teachers only ever played alone, so the learner gives every sample of a multi-seat game the
    group ``SKIP`` (``cond[:, 1]`` = the game's seat count); a micro-batch of that group gets no kick term and no
    teacher runs for it (its rows learn from the PPO loss alone)."""

    SKIP = -1

    def __init__(self, char_ids: list[int], nets: list[SpireNet], names: list[str],
                 device: str | None = None, compile_nets: bool = False, solo_only: bool = False) -> None:
        super().__init__()
        self.solo_only = bool(solo_only)
        self.skipped = [0, 0]  # diagnostics: micro-batches / rows that got no teacher (solo_only)
        self.char_ids, self.names = list(char_ids), list(names)
        self.nets = torch.nn.ModuleList(nets)
        self.rows_seen = [0] * len(nets)  # diagnostics: rows routed to each teacher
        self.remote = None if not device else torch.device(device)
        if self.remote is not None:
            self.nets.to(self.remote)
        # eager, a teacher's forward costs the learner's Python thread ~55 ms per micro-batch (the compiled student's:
        # ~8 ms), more than half of the whole step: compile them like the stepper compiles the student
        self._fwd = [torch.compile(n, dynamic=True) for n in self.nets] if compile_nets else list(self.nets)
        self.route: int | None = None
        self._slot = {c: i for i, c in enumerate(self.char_ids)}
        self._calls = 0

    def _apply(self, fn, recurse=True):  # type: ignore[no-untyped-def]
        if self.remote is not None:  # the learner's .to(its device) must not move the teachers off their card
            return self
        return super()._apply(fn, recurse)

    @staticmethod
    def _capturing(t: Tensor) -> bool:
        return bool(t.is_cuda and torch.cuda.is_current_stream_capturing())

    def _note(self, i: int, n: int) -> None:
        self.rows_seen[i] += n
        self._calls += 1
        if self._calls in (50, 500) or self._calls % 5000 == 0:
            print(f"[routed-teacher] device={self.remote or 'learner'} calls={self._calls} rows="
                  f"{dict(zip(self.names, self.rows_seen))} solo_only={self.solo_only} "
                  f"skipped_micros={self.skipped[0]} skipped_rows={self.skipped[1]}", flush=True)

    def start(self, batch: dict[str, Tensor]):  # type: ignore[no-untyped-def]
        """Launch the routed teacher's forward on its own card; None = not applicable (use ``forward``)."""
        cond = batch["cond"]
        if self.remote is None or self.route is None or self._capturing(cond):
            return None
        i = self._slot[self.route]  # KeyError: a micro-batch of a character without a teacher
        self._note(i, int(cond.shape[0]))
        rb = {k: (v.to(self.remote, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
        o = self._fwd[i](rb)
        return o["logits"], o["value"], cond.device

    @staticmethod
    def finish(pending) -> dict[str, Tensor]:  # type: ignore[no-untyped-def]
        lg, v, home = pending
        return {"logits": lg.to(home, non_blocking=True), "value": v.to(home, non_blocking=True)}

    def forward(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        pending = self.start(batch)
        if pending is not None:
            return self.finish(pending)
        home = batch["cond"].device
        static = self._capturing(batch["cond"])  # a captured graph cannot branch
        assert not (static and self.remote is not None), "a routed teacher on another card cannot be captured"
        if self.remote is not None:
            batch = {k: (v.to(self.remote, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
        ch = batch["cond"][:, 2]
        if self.route is not None and not static:  # one character, known on the host
            i = self._slot[self.route]
            self._note(i, int(ch.shape[0]))
            o = self._fwd[i](batch)
            return {"logits": o["logits"].to(home), "value": o["value"].to(home)}
        logits = value = None
        for i, (cid, net) in enumerate(zip(self.char_ids, self.nets)):
            m = ch == cid
            if not static:
                n = int(m.sum())
                if n == 0:
                    continue
                self.rows_seen[i] += n
            o = net(batch)
            if logits is None:
                logits, value = o["logits"], o["value"]
            else:
                logits = torch.where(m[:, None], o["logits"], logits)
                value = torch.where(m, o["value"], value)
        if logits is None:  # no row of a taught character (cannot happen when the lineups are covered)
            o = self.nets[0](batch)
            logits, value = o["logits"], o["value"]
        return {"logits": logits.to(home), "value": value.to(home)}


def load_teacher(path: str | Path, tok: "Tokenizer", catalog: "Catalog | None",
                 student: ModelConfig) -> tuple[torch.nn.Module, str]:
    """``path`` = a checkpoint (upstream behaviour, one teacher for every row) or a ``.json`` file mapping character
    names to checkpoints (:class:`RoutedTeacher`); the sha256 of a routed teacher is that of its sorted
    ``NAME:sha256`` list."""
    if not str(path).endswith(".json"):
        return _load_one_teacher(path, tok, catalog, student)
    assert catalog is not None, "a routed teacher needs the catalog (character ids)"
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = [str(e).upper().split(".")[-1] for e in catalog.vocab["character"].entries]
    ids, nets, names, shas = [], [], [], []
    device = spec.get("_device")  # optional: the card the teachers run on (keys with "_" are not characters)
    for name in sorted(k for k in spec if not k.startswith("_")):
        assert name in entries, f"routed teacher: unknown character {name!r} (vocab: {entries})"
        net, sha = _load_one_teacher(spec[name], tok, catalog, student)
        ids.append(entries.index(name)); nets.append(net); names.append(name); shas.append(f"{name}:{sha}")
    assert nets, f"{path}: no teachers"
    return (RoutedTeacher(ids, nets, names, device, bool(spec.get("_compile")),
                          bool(spec.get("_solo_only"))).eval().requires_grad_(False),
            hashlib.sha256("|".join(shas).encode()).hexdigest())


def _load_one_teacher(path: str | Path, tok: "Tokenizer", catalog: "Catalog | None",
                      student: ModelConfig) -> tuple[SpireNet, str]:'''
s = s.replace(old_head, new_block)
s += PROF_HELPERS
p.write_text(s, encoding="utf-8", newline="\n")
print("patched spire/kickstart.py")


# ---- part 2: single-character micro-batches when the learner runs without CUDA graphs ------------------------------
p = Path("spire/trainstep.py"); s = p.read_text(encoding="utf-8")
if "groups: np.ndarray | None = None" not in s:
    old = '''def bucket_micros(mb: np.ndarray, buckets: np.ndarray, cfg: "PPOConfig") -> list[tuple[int, np.ndarray]]:'''
    assert old in s
    s = s.replace(old, '''def bucket_micros(mb: np.ndarray, buckets: np.ndarray, cfg: "PPOConfig",
                  groups: np.ndarray | None = None) -> list[tuple[int, np.ndarray]]:''')
    old = '''    b = buckets[mb]
    order = np.argsort(-b, kind="stable")
    idx, bs = mb[order], b[order]
    out: list[tuple[int, np.ndarray]] = []
    if not len(idx):
        return out
    cuts = np.flatnonzero(np.diff(bs)) + 1
'''
    assert old in s
    s = s.replace(old, '''    b = buckets[mb]
    if groups is None:
        order = np.argsort(-b, kind="stable")
        gs = None
    else:  # multi-teacher kickstart: inside a bucket the samples of one group (acting character) stay together
        # few coarse token buckets: one micro-batch per (character, coarse bucket) is otherwise ~100 samples and
        # the step is all overhead (a micro-batch's padded length is its largest sample's, so mixing is safe)
        coarse = np.array(sorted(int(x) for x in os.environ.get("SPIRE_KICK_BUCKETS", "64,128,224,384").split(",")))
        b = coarse[np.minimum(np.searchsorted(coarse, b), len(coarse) - 1)]
        g = groups[mb]
        order = np.lexsort((g, -b))
        gs = g[order]
    idx, bs = mb[order], b[order]
    out: list[tuple[int, np.ndarray]] = []
    if not len(idx):
        return out
    change = np.diff(bs) != 0
    if gs is not None:
        change |= np.diff(gs) != 0
    cuts = np.flatnonzero(change) + 1
''')
    if "\nimport os\n" not in s:
        s = s.replace("\nimport numpy as np\n", "\nimport os\n\nimport numpy as np\n", 1)
        assert "\nimport os\n" in s
    old = '''            if self.critic:  # forward_critic: the same trunk outputs plus the tower's (notes/critic/contract.md 2.2)
                views = {k: v for k, v in r.views.items() if k != "crit"}
                out = self.fwd_critic(views, r.views["crit"])
            else:
                out = self.fwd(views)
            if self.teacher is not None:
                with torch.no_grad():
                    t_out = self.teacher(views)
'''
    assert s.count(old) == 1
    s = s.replace(old, '''            t_pending = None
            t_dev = getattr(self.teacher, "remote", None)
            # solo-only teachers: a micro-batch of multi-seat samples (route SKIP) has no teacher and no kick term
            t_skip = self.teacher is not None and getattr(self.teacher, "route", None) == -1
            if t_skip:
                self.teacher.skipped[0] += 1
                self.teacher.skipped[1] += int(views["cond"].shape[0])
            pk = kick_prof_begin((self.device, t_dev)) if self.teacher is not None else None
            if self.teacher is not None and not t_skip and not self.critic and hasattr(self.teacher, "start"):
                with torch.no_grad():  # a routed teacher on its own card: launched first, runs beside the student
                    t_pending = self.teacher.start(views)
            kick_prof(pk, "teacher_fwd", t_dev)
            if self.critic:  # forward_critic: the same trunk outputs plus the tower's (notes/critic/contract.md 2.2)
                views = {k: v for k, v in r.views.items() if k != "crit"}
                out = self.fwd_critic(views, r.views["crit"])
            else:
                out = self.fwd(views)
            kick_prof(pk, "student_fwd", self.device)
            if self.teacher is not None and not t_skip:
                with torch.no_grad():
                    t_out = self.teacher(views) if t_pending is None else self.teacher.finish(t_pending)
''')
    old = """        if self.teacher is not None:
            assert self.kick_acc is not None
            loss = loss + kick_loss("""
    assert s.count(old) == 1
    s = s.replace(old, """        if self.teacher is not None and "teacher_logits" in out:
            assert self.kick_acc is not None
            loss = loss + kick_loss(""")
    old = "        loss.backward()\n        with torch.no_grad():\n            kl = ((ratio_ref - 1) - log_ratio_ref) * pmf\n"
    assert s.count(old) == 1
    s = s.replace(old, "        kick_prof(pk, \"loss\", self.device)\n        loss.backward()\n"
                       "        kick_prof(pk, \"backward\", self.device, end=True)\n        with torch.no_grad():\n"
                       "            kl = ((ratio_ref - 1) - log_ratio_ref) * pmf\n")
    old = "from .kickstart import distil_sums, kick_loss, smooth_table\n"
    assert s.count(old) == 1
    s = s.replace(old, "from .kickstart import distil_sums, kick_loss, kick_prof, kick_prof_begin, smooth_table\n")
    p.write_text(s, encoding="utf-8", newline="\n")
    print("patched spire/trainstep.py")

p = Path("spire/learner.py"); s = p.read_text(encoding="utf-8")
if "_micro_groups" not in s:
    old = "            micros = bucket_micros(mb, buckets, cfg)\n"
    assert s.count(old) == 1
    s = s.replace(old, "            micros = bucket_micros(mb, buckets, cfg, self._micro_groups(blk))\n")
    old = "    def _minibatch_fast(self, blk: SampleBlock, mb: np.ndarray, buckets: np.ndarray, pf: np.ndarray,\n"
    assert s.count(old) == 1
    s = s.replace(old, '''    def _micro_groups(self, blk: Any) -> np.ndarray | None:
        """Multi-teacher kickstart without CUDA graphs: every sample's acting character, so that a micro-batch holds
        one character and :class:`spire.kickstart.RoutedTeacher` runs one teacher for it (None = upstream batching).
        With solo-only teachers the samples of multi-seat games form the group -1 (``RoutedTeacher.SKIP``)."""
        t = self.teacher
        st = self.stepper
        if t is None or not hasattr(t, "char_ids") or st is None or st.graphs or self.replica is not None:
            return None
        cached = getattr(self, "_micro_groups_cache", None)
        if cached is None or cached[0] is not blk:
            c = np.asarray(blk.cond)
            g = np.ascontiguousarray(c[:, 2]).astype(np.int64)
            if getattr(t, "solo_only", False):  # samples of multi-seat games: one group, no teacher
                g[c[:, 1] != 1] = -1
                if not getattr(self, "_micro_groups_said", False):
                    self._micro_groups_said = True
                    print(f"[routed-teacher] solo_only: seat counts of the first block {np.bincount(c[:, 1].astype(np.int64), minlength=5).tolist()}", flush=True)
            cached = (blk, g)
            self._micro_groups_cache = cached
        return cached[1]

''' + old)
    old = """        if rep is None:
            for bucket, idx in micros:
                if crit is None:
"""
    assert s.count(old) == 1
    s = s.replace(old, """        if rep is None:
            route_groups = self._micro_groups(blk)
            for bucket, idx in micros:
                if route_groups is not None:  # one character per micro-batch: the routed teacher is told which
                    g = route_groups[idx]
                    self.teacher.route = int(g[0]) if len(g) and bool((g == g[0]).all()) else None
                if crit is None:
""")
    old = """                acc.micro += 1
                acc.samples += len(idx)
        else:
            sides = rep.assign(micros)
"""
    assert s.count(old) == 1
    s = s.replace(old, """                acc.micro += 1
                acc.samples += len(idx)
            if route_groups is not None and self.teacher is not None:
                self.teacher.route = None
        else:
            sides = rep.assign(micros)
""")
    p.write_text(s, encoding="utf-8", newline="\n")
    print("patched spire/learner.py")
