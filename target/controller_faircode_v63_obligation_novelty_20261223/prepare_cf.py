"""Use only the sealed counterfactual packets, never their construction key."""
from collections import Counter
from bound import ROOT,require,strict,read
from checks import digest

POOL='7fab3ddbba2c6febd5704d91f2df919cd72b67b2e4934403b1acb1f2dc1e766a'


def packets():
    src=ROOT/'dev_cf_blind_01'
    summary=strict(read(src/'summary.json',POOL))
    data=strict(read(src/'packets.json',summary['packets_sha256']))
    require(len(data)==168,'unexpected packet count')
    rows={};lookup={};freq=Counter()
    for token,p in data.items():
        require(set(p)=={'code','question','language','public_test','criteria','initial_observation','observation_verified'}
                and p['observation_verified'] is False,'unknown packet fields')
        core=dict(code=p['code'],question=p['question'],language=p['language'],public_test=p['public_test'],
                  split='development',items=p['criteria'])
        identifier='cf_'+digest(core)
        rows[identifier]=dict(case_id=identifier,**core)
        lookup[token]=identifier
        freq[identifier,p['initial_observation']]+=1
    require(all(len({h for i,h in freq if i==cid})==3 and len({n for (i,h),n in freq.items() if i==cid})==1
                for cid in rows),'unbalanced intervention')
    return rows,lookup,data
