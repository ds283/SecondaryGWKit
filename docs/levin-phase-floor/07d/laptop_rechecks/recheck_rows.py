import csv, json
from fractions import Fraction as F
st=json.load(open("/private/tmp/claude-35086/-Users-ds283-Documents-Code-SecondaryGWKit/cff1227b-41d0-4487-a706-efd137a71485/scratchpad/cb07d/rows_read.out")); r32,r33=[st[k] for k in st]
def find(path,key):
    m=[r for r in csv.DictReader(open(path)) if (float(r['k']),float(r['q']),float(r['r']),float(r['z_response']))==key]; assert len(m)==1,len(m); return m[0]
c07d='07d/rehearsal/out/qsi_rows_r32_r33.csv'
ku=(1e5,1e5,1e5,1752542211.3413053); a,b=r32[repr(ku)],r33[repr(ku)]
p=find('07a/rehearsal/out/qsi_rows_r29_r30.csv',ku)
print("untouched row",ku)
print("  R32 store", a['total'], a['total_abserr'], "| R33 store", b['total'], b['total_abserr'], "| 07a committed R30", p['total_30'], p['total_abserr_30'])
print("  all three equal in hex:", a['total']==b['total']==p['total_30'] and a['total_abserr']==b['total_abserr']==p['total_abserr_30'])
km=(1e6,1e5,1e6,2284.251956909201); a,b=r32[repr(km)],r33[repr(km)]
p=find('07c/rehearsal/out/qsi_rows_r31_r32.csv',km); q=find(c07d,km)
print("most-moved row (largest S3 ratio)",km)
print("  R32 store", a['total'], a['total_abserr'], "| 07c committed R32", p['total_32'], p['total_abserr_32'], "equal:", a['total']==p['total_32'] and a['total_abserr']==p['total_abserr_32'])
print("  R33 store", b['total'], b['total_abserr'], "| 07d table R33", q['total_33'], q['total_abserr_33'], "equal:", b['total']==q['total_33'] and b['total_abserr']==q['total_abserr_33'])
t2,t3,e2,e3=[F(float.fromhex(x)) for x in (a['total'],b['total'],a['total_abserr'],b['total_abserr'])]; d=abs(t3-t2)
for name,mine,ag in [("|dT|/e32",d/e2,q['abs_dtotal_over_abserr32']),("|dT|/e33",d/e3,q['abs_dtotal_over_abserr33']),("|dT|/(e32+e33)",d/(e2+e3),q['s3_abs_dtotal_over_sum_abserr'])]:
    print(f"  {name} exact {float(mine)!r} agent {ag} equal {repr(float(mine))==ag}")
