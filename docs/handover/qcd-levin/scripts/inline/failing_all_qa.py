import csv,sys
from collections import Counter
R=list(csv.DictReader(sys.stdin))
f=[r for r in R if r['converged']=='False']
print('Q-a failing groups', len(f), Counter((r['total_converged'], r['touches']) for r in f))
