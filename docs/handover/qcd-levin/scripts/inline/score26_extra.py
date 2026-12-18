# handover prompt 26: counts quoted in verification.md beyond logs/score26.out, from out/score/calls.csv (inline, saved)
import csv
from collections import Counter
C=list(csv.DictReader(open('out/score/calls.csv')))
print('verdict vs declared by number of readings:', sorted(Counter((c['n_readings'],c['v_declared']) for c in C).items()))
print('verdict vs request by number of readings:', sorted(Counter((c['n_readings'],c['v_request']) for c in C).items()))
for nr in ('4','2'):
    xs=sorted(abs(float(c['a_minus_b']))/float(c['abserr']) for c in C if c['n_readings']==nr)
    print(f'readings {nr}: |a-b|/declared: min {xs[0]:.3g} median {xs[len(xs)//2]:.3g} max {xs[-1]:.3g}')
    ys=sorted(float(c['err_over_abserr']) for c in C if c['n_readings']==nr)
    print(f'readings {nr}: true/declared: min {ys[0]:.3g} median {ys[len(ys)//2]:.3g} max {ys[-1]:.3g}')
    zs=sorted(float(c['cycles']) for c in C if c['n_readings']==nr)
    print(f'readings {nr}: cycles: min {zs[0]:.3g} max {zs[-1]:.3g}')
f=[c for c in C if c['failing']=='True']
print('failing referenced calls: untrusted', sorted(Counter(c['untrusted'] for c in f).items()), 'guard_at_depth_max', sorted(Counter(c['guard_at_depth_max'] for c in f).items()), 'max_depth', sorted(Counter(c['max_depth'] for c in f).items()))
cv=[c for c in C if c['failing']=='False']
print('converged referenced calls: untrusted', sorted(Counter(c['untrusted'] for c in cv).items()), 'guard', sorted(Counter(c['guard_at_depth_max'] for c in cv).items()))
print('failing: true/request max %.3g; scaled true / row request max %.3g' % (max(float(c['err_over_request']) for c in f), max(float(c['err_scaled_over_row_request']) for c in f)))
print('failing: ref (a) converged', Counter(c['ref_a_converged'] for c in f))
