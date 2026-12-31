from trace374 import *
archive()
for r,z in loaded():
    h=z['arms']['deep'];m=facts366(r,h)
    if not m['detected']:continue
    a=next(a for a in h if a['state'] in FAILS)
    if m['attributed']:
        print(r['fn'],[(i,r['checks'][int(i)-1],a['scope'][i][0]) for i in a['scope']])
    elif a['state']=='EXCEPTION' or r['fn'] in ('maximumHappinessSum','countSubarrays'):
        print(r['fn'],a['event']['lines'],a['event']['edges'],masked(r,True)['program'][:700])
    elif r['fn']=='abba':
        print('case_match',[(b['event']['expected'],b['event']['actual'][:16]) for b in h if b['state'] in FAILS])
