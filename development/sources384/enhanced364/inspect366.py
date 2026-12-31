from stats366 import *
def inspect():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    receipt=checked('review366',P366);assert read(N/'stats366.json')['receipt']==receipt
    counts=defaultdict(Counter)
    for z in map(json.loads,(N/'review366/predictions.jsonl').read_bytes().splitlines()):
        if 'arms' not in z:continue
        for name,h in z['arms'].items():
            for j,a in enumerate(h):
                counts[name+str(j+1)][a['status']]+=1
                if name=='deep' and j:
                    counts['offers'][('local' if a['edit_options'] else 'open')+'_'+a['status']]+=1
                    counts['continuation'][h[0]['state']+'_'+a['status']]+=1
            if z['hypothesis']=='':counts['lead']['blank_'+name]+=1
    print(dump(dict(counts)))
if __name__=='__main__':inspect()
