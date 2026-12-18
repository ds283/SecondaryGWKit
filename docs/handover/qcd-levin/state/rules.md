# handover prompt 26 — rules, fixed before any listing, ranking or reference

Written 2026-12-18 on the Mac Studio (mps026298), at the dispatch SHA fa91dc6a829be502b1676b916184cd8d75112450,
before any of Q-a's, Q-b's or L-a's rows was listed by this prompt. What had been read before this file: the prompt,
the board, `CERTIFICATION.md`, prompt 24's review scripts and their outputs (`qsi_flips_Q.txt`,
`qsi_groupnorm_Q.txt`, `qsi_work.txt`), and the production code. No reading was opened by this prompt before it.

## 1. Row keys

A row is the tuple $(k, q, r, z_{\rm response})$, each a double: $k, q, r$ the `wavenumber.k_inv_Mpc` of the row's
three `wavenumber_exit_time` records, and $z_{\rm response}$ the `redshift.z` of its response redshift, read as
`qsi_flips.py` reads them (`float.fromhex` of the reading's hex). Rows are matched between Q-b and Q-a by this tuple,
compared as doubles (equal iff equal bit patterns, all being positive and finite), and written as hex.
**Order:** rows are sorted by the tuple's doubles, $k$ first. For positive doubles this is the order of their IEEE
bit patterns, i.e. of the hex values read as numbers (not of the hex strings as text).

## 2. A group's place

- A group belongs to a Levin sub-interval of `metadata.WKB_Levin.subintervals`, with `z_max` and `z_min` as stored.
- The declared points are the row's `metadata.partition.declared_points`, each `{factor, z}`. The same $z$ may be
  declared by more than one factor; the **factor** of a point is the set of its labels, written joined by `+` in the
  order G, Tq, Tr (e.g. `G`, `G+Tq`, `Tq+Tr`).
- **The rounding.** `build_partition` works in $u=\log(1+z)$. A declared point at $u$ is appended to the edge list
  as the same double $u$; every sub-interval's bounds are stored as `exp(u) - 1.0` of its edges, and every declared
  point is stored as `exp(u) - 1.0` of its own $u$. So a sub-interval edge made by a point and the point's stored
  $z$ are the same expression of the same double, and **"touches a point" is exact double equality** between the
  sub-interval's `z_max` or `z_min` and a declared point's `z`. No tolerance is used. (A point within
  `MIN_SUBINTERVAL_LOG_WIDTH` of another edge raises in `build_partition`, so it cannot be merged silently.)
- **Side.** A sub-interval whose `z_min` equals a point lies **above** it (larger $z$); one whose `z_max` equals a
  point lies **below** it. A sub-interval may touch two points (above one, below another); it then belongs to both
  places, and each is reported.
- **Which point.** A point is named by its $z$: **D** (QCD's discontinuity) if $|\ln(z/8.64\times10^{11})|<0.01$,
  **K** (the kink) if $|\ln(z/1.19\times10^{10})|<0.01$, otherwise **P** followed by its $z$ to four significant
  figures. The table also gives the exact $z$ as hex.
- A group in a sub-interval that touches no point is placed against the **nearest** declared point of its row, by
  $|\ln((1+z_{\rm edge})/(1+z_{\rm point}))|$ over both edges, with its side, and is reported as **not touching**.
- **Width** of a sub-interval: $\log(1+z_{\max})-\log(1+z_{\min})$ formed with `math.log1p` from the stored $z$.
  This recovers the partition's $u$ only to about an ulp of $u$; it is used for widths, never for equality.

## 3. Cycles

A group's cycles on its sub-interval are $|\theta(x_a)-\theta(x_b)|/2\pi$, with $\theta$ the group's own phase
callable `theta["theta"]` as passed to `adaptive_levin_sincos` in the replay (§3.1 of the prompt), evaluated at the
two ends of its `x_span`. Not estimated from $k$. Where no replay was made, cycles are "not measured".

## 4. The sample for §3.2

Chosen from keys and places alone, with no value, abserr, reference or work count looked at.

**Classes.** For a row, its classes are the tuples (k, point, side, factor) of §2. For a True→False row, they are
the places of its **failing groups** (Q-a `converged` False) that touch a point; a failing group touching no point
contributes the class (k, "none", nearest point's name and side, its factor). For a control row, they are the
places of every Levin sub-interval of the row that touches a point.

**The 12 rows.** From the 65 rows whose `total_converged` is True in Q-b and False in Q-a:
1. For each class, its **first row**: the first in the order of §1 among rows having that class.
2. Order the classes: for each $k$ in ascending order, its classes ordered by their first row (ties between classes
   sharing a first row broken by point name, then side "above" before "below", then factor string). Then take the
   classes **round-robin across $k$**: the first class of the smallest $k$, the first of the next $k$, ..., then the
   second class of each $k$, and so on, skipping a $k$ whose classes are used up.
3. Walk that order and take each class's first row, skipping a row already taken. **Stop at 12 rows**, or when the
   classes run out.

**The 4 controls.** From the rows whose `total_converged` is True in both Q-b and Q-a and whose Q-a partition
(`metadata.partition.subintervals`) has more sub-intervals than Q-b's: the same steps 1-3 with the control classes,
stopping at 4 rows.

The classes found, the first row of each and the count each yields are written to `state/sample.json` and quoted in
the record.

**Calls referenced, per sampled row:** every phase-group call of every Levin sub-interval that touches a declared
point, and every failing group's call wherever it is. A call is (row, sub-interval index in
`WKB_Levin.subintervals`, group label).

## 5. Honest

B2-AT-HEAD §7.2, quoted: "A call is scored **honest** when $|{\rm value}-{\rm ref}|+{\rm scatter}\le$ its declared
error, and **dishonest** when $|{\rm value}-{\rm ref}|-{\rm scatter}>$ it." Otherwise **between**. Here:
- value and declared error are the call's own `value` and `abserr` as `adaptive_levin_sincos` returned them, in the
  integral's unscaled units (the stored group values divided by $1+z_{\rm response}$ are the same up to that one
  multiplication; the scoring uses the call's own numbers from the replay);
- ref is reference (b) (`tools/filon_reference.py`, route B, the FCC reading at resolution 2) and scatter is its
  four readings' spread (`reference()["scatter"]`);
- the same rule is applied a second time with "its declared error" replaced by the call's **request**
  $\max(\mathrm{atol\ share}, \mathrm{rtol}\,|{\rm value}|)$, and a third time, scaled by $1+z_{\rm response}$, by the
  row's request $\max(\mathrm{rtol}\,|{\rm total}|, A_{\rm row})$. All three verdicts are reported.

**The reference's own verdict** (`counts`) is taken with tolerance equal to the call's declared error. A reference
that does not count is reported, and the call's verdict is then also given against reference (a).

**Reference (a)** is `adaptive_levin_sincos` on the captured call with `rtol` and `atol` each divided by 100 and every
other argument as captured. Where (a) and (b) differ by more than (b)'s scatter, (b) is the reference and the
difference is reported.

**A row's true total error** is $\sum_{\rm referenced}(1+z_{\rm response})(\mathrm{value}-\mathrm{ref})$, with, stated
separately, $\sqrt{\sum_{\rm not\ referenced}\mathrm{abserr}_{\rm stored}^2}$ over the groups and `numeric_quad`
sub-intervals not referenced. It is compared with `total_abserr` and with the row's request.

## 6. Expectations (P-26), fixed before the references

- **P-26.1** every failing group (all 76 in the 65 rows) sits in a sub-interval that touches a declared point;
- **P-26.2** every sampled failing group's value is honest against its declared error, or its true error is within
  the row's request;
- **P-26.3** every sampled row's total (12 and 4 controls) is within its request: true total error, plus the
  unreferenced remainder, at most $\max(\mathrm{rtol}\,|{\rm total}|, A_{\rm row})$.

A failed expectation is reported, not explained away.

## 7. Bit-for-bit

A replayed row reproduces when `total`, `total_abserr`, `total_converged`, `total_within_request` and, for every
group of every Levin sub-interval, `value` and `abserr` are equal to the stored ones as doubles (by hex), and the
flags equal as booleans. The stored values are read from the Q-a store itself (the pool's read-only lookup), and
checked also against Q-a's reading. One bit different in one row is a stop.
