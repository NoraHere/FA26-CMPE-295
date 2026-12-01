"""Independent CPU verification. Does not import generator or execute supplied Python."""
import argparse
import ast
from collections import Counter
from functools import reduce
import hashlib
import itertools
import json
import math
import operator
from pathlib import Path


def require(condition, message):
    if not condition: raise ValueError(message)


class Returned(Exception):
    def __init__(self,value): self.value=value


class RestrictedTrace:
    """Tiny AST interpreter: no attributes, imports, eval, exec, filesystem or arbitrary calls."""
    def __init__(self): self.steps=0; self.functions={}
    def expr(self,node,env):
        self.steps+=1
        require(self.steps<100000,'trace instruction bound exceeded')
        if isinstance(node,ast.Constant): return node.value
        if isinstance(node,ast.Name): return env[node.id]
        if isinstance(node,ast.List): return [self.expr(x,env) for x in node.elts]
        if isinstance(node,ast.Dict): return {self.expr(k,env):self.expr(v,env) for k,v in zip(node.keys,node.values)}
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub): return -self.expr(node.operand,env)
        if isinstance(node,ast.BinOp):
            functions={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Mod:operator.mod}
            require(type(node.op) in functions,'unsupported binary operator')
            return functions[type(node.op)](self.expr(node.left,env),self.expr(node.right,env))
        if isinstance(node,ast.Compare):
            require(len(node.ops)==1 and isinstance(node.ops[0],ast.Eq),'unsupported comparison')
            return self.expr(node.left,env)==self.expr(node.comparators[0],env)
        if isinstance(node,ast.Subscript):
            value=self.expr(node.value,env)
            if isinstance(node.slice,ast.Slice):
                parts=[self.expr(x,env) if x is not None else None for x in (node.slice.lower,node.slice.upper,node.slice.step)]
                return value[slice(*parts)]
            return value[self.expr(node.slice,env)]
        if isinstance(node,ast.Call):
            require(isinstance(node.func,ast.Name) and not node.keywords,'unsupported call')
            args=[self.expr(x,env) for x in node.args]
            if node.func.id=='range':
                result=range(*args); require(len(result)<1000,'range too large'); return result
            require(node.func.id in self.functions,'unapproved function')
            fun=self.functions[node.func.id]
            local=dict(zip([x.arg for x in fun.args.args],args))
            try: self.block(fun.body,local)
            except Returned as ret: return ret.value
            return None
        raise ValueError('unsupported AST expression '+type(node).__name__)
    def assign(self,target,value,env):
        if isinstance(target,ast.Name): env[target.id]=value
        elif isinstance(target,ast.Subscript): self.expr(target.value,env)[self.expr(target.slice,env)]=value
        else: raise ValueError('unsupported assignment')
    def block(self,nodes,env):
        for node in nodes:
            self.steps+=1; require(self.steps<100000,'statement bound exceeded')
            if isinstance(node,ast.Assign):
                require(len(node.targets)==1,'multiple assignment unsupported')
                self.assign(node.targets[0],self.expr(node.value,env),env)
            elif isinstance(node,ast.For):
                require(not node.orelse,'for else unsupported')
                for value in self.expr(node.iter,env): self.assign(node.target,value,env); self.block(node.body,env)
            elif isinstance(node,ast.If): self.block(node.body if self.expr(node.test,env) else node.orelse,env)
            elif isinstance(node,ast.FunctionDef):
                require(not node.decorator_list and len(node.args.args)==1 and not node.args.defaults,'unsupported function signature')
                self.functions[node.name]=node
            elif isinstance(node,ast.Return): raise Returned(self.expr(node.value,env))
            else: raise ValueError('unsupported AST statement '+type(node).__name__)
    def run(self,code):
        env={}; self.block(ast.parse(code,mode='exec').body,env); return env['result']


def independent(f,p):
    if f in ('loops','slices','dict_updates','branches','recursion'):
        return RestrictedTrace().run(p['code'])
    if f=='percent':
        numerator=p['initial_cents']; denominator=1
        for d in p['discounts']: numerator*=100-d; denominator*=100
        g=math.gcd(numerator,denominator); return f'{numerator//g}/{denominator//g}'
    if f=='fractions':
        denominator=math.lcm(*(b for a,b in p['terms']))
        numerator=sum(a*(denominator//b) for a,b in p['terms'])
        g=math.gcd(numerator,denominator); return f'{numerator//g}/{denominator//g}'
    if f=='rates':
        total=0
        for speed,duration in p['segments']:
            for _ in range(duration): total+=speed
        return total
    if f=='modular':
        answers=[x for x in range(p['modulus']) if all(x % m==r for m,r in p['congruences'])]
        require(len(answers)==1,'congruences not unique'); return answers[0]
    if f=='budget':
        ledger=[p['start'],-p['fee']]+p['credits']
        for quantity,price in p['lines']: ledger.extend([-price]*quantity)
        return sum(ledger)
    if f=='truth_table':
        names=p['variables']; size=2**len(names); all_bits=(1<<size)-1
        masks={name:sum(1<<row for row in range(size) if (row>>k)&1) for k,name in enumerate(names)}
        def bits(tree):
            if isinstance(tree,str): return masks[tree]
            if tree[0]=='not': return all_bits ^ bits(tree[1])
            return reduce(operator.and_ if tree[0]=='and' else operator.or_,(bits(t) for t in tree[1:]))
        return bits(p['formula']).bit_count()
    if f=='ordering':
        remaining={v for edge in p['before'] for v in edge}; result=[]
        while remaining:
            eligible=[v for v in remaining if all(a not in remaining for a,b in p['before'] if b==v)]
            require(len(eligible)==1,'ordering not unique or cyclic'); v=eligible[0]; result.append(v); remaining.remove(v)
        return result
    if f=='sets':
        answer=[]
        for x in p['universe']:
            a,b,c,d=(x in p['sets'][k] for k in 'ABCD')
            include=[(a or b) and not c,(a and b) or d,(a or d) and not(b and c),(a and not b) or(c and d)][p['operation']]
            if include: answer.append(x)
        return answer
    if f=='conditionals':
        def provable(symbol,visiting):
            if symbol in p['facts']: return True
            if symbol in visiting: return False
            return any(all(provable(q,visiting|{symbol}) for q in ins) for ins,out in p['rules'] if out==symbol)
        return sorted(x for x in p['symbols'] if provable(x,set()))
    if f=='constraints':
        answer=[]
        for x,y in itertools.product(range(1,p['limit']+1),repeat=2):
            if x+y!=p['target'] or x>=y or x==p['exclude']: continue
            if bool((y-x)&1)!=p['odd_difference']: continue
            answer.append([x,y])
        return answer
    if f=='latest_revision':
        seen=set(); total=0
        for r in sorted(p['records'],key=lambda r:-r['rev']):
            if r['key'] not in seen: total+=r['value']; seen.add(r['key'])
        return total
    if f=='filter_aggregate':
        total=0
        for r in p['records']:
            if not r['approved']: continue
            if r['units']<p['min_units'] or r['units']>p['cap']: continue
            if p['dept']!='any' and r['dept']!=p['dept']: continue
            for _ in range(r['units']): total+=r['price']
        return total
    if f=='multi_hop':
        reachable={p['start']}
        for table in p['tables']: reachable={v for k,v in table.items() if k in reachable}
        require(len(reachable)==1,'lookup not unique')
        return next(v for k,v in p['terminal'].items() if k in reachable)
    if f=='ranking':
        work=list(p['records']); result=[]
        while len(result)<p['take']:
            best=work[0]
            for row in work[1:]:
                score_better=row['score']>best['score']
                tie_better=row['faults']<best['faults'] or (row['faults']==best['faults'] and row['id']<best['id'])
                if score_better or (row['score']==best['score'] and tie_better): best=row
            result.append(best['id']); work.remove(best)
        return result
    if f=='exceptions':
        chargeable=[r for r in p['records'] if not r['waived']]
        custom=[r for r in chargeable if r['id'] in p['overrides']]
        ordinary=[r for r in chargeable if r['id'] not in p['overrides']]
        return sum(p['overrides'][r['id']] for r in custom)+sum(p['rates'][r['category']] for r in ordinary)
    if f=='sort_unique':
        output=[]
        for x in p['values']:
            if x in output: continue
            pos=0
            while pos<len(output) and ((output[pos]>x) if p['descending'] else (output[pos]<x)): pos+=1
            output.insert(pos,x)
        return output
    if f=='filter_transform':
        output=[]
        indices=range(len(p['values'])-1,-1,-1) if p['reverse'] else range(len(p['values']))
        for index in indices:
            x=p['values'][index]
            if x>=p['minimum'] and x%p['divisor']==0 and len(output)<p['take']:
                y=p['offset']
                for _ in range(p['multiplier']): y+=x
                output.append(y)
        return output
    if f=='priority':
        result=[]
        for record in p['records']:
            output=p['default']
            for tag,label in p['rules'][::-1]:
                if tag in record: output=label
            result.append(output)
        return result
    if f=='string_ops':
        indices=list(range(p['drop'],len(p['words'])))
        if p['reverse']: indices.sort(reverse=True)
        result=''
        for index in indices:
            if result: result+=p['separator']
            for c in p['words'][index]: result+=chr(ord(c)-32) if p['upper'] and 'a'<=c<='z' else c
        return result
    if f=='json_paths':
        result=[]
        for path in p['paths']:
            current=p['object']
            for component in path: current=current[component]
            result.append(current)
        return result
    raise ValueError('unknown family '+f)


def read_rows(path): return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
def digest(text): return hashlib.sha256(text.encode()).hexdigest()


def validate(directory):
    public=read_rows(directory/'items.jsonl'); keys=read_rows(directory/'answer-key.jsonl'); requests=read_rows(directory/'requests.jsonl')
    require(len(public)==len(keys)==500 and len(requests)==1000,'wrong overall counts')
    require(len({r['id'] for r in public})==500,'duplicate IDs')
    require(len({r['problem'] for r in public})==500,'duplicate base problem text')
    keymap={r['id']:r for r in keys}; require(set(keymap)=={r['id'] for r in public},'key IDs mismatch')
    require(all(v==100 for v in Counter(r['domain'] for r in keys).values()),'domain imbalance')
    require(len({r['domain'] for r in keys})==5 and len({r['family'] for r in keys})==25,'domain/family count')
    require(Counter(r['candidate_correct'] for r in keys)=={True:250,False:250},'candidate balance')
    require(Counter(r['split'] for r in keys)=={'DEV':100,'TEST':400},'split balance')
    require(Counter(r['format'] for r in keys)==dict.fromkeys(['binary_only','explanation_final','json_verdict','evidence_final','pairwise'],100),'format balance')
    require(Counter(r['pairwise_gold'] for r in keys if r['format']=='pairwise')=={'A':50,'B':50},'pair position imbalance')
    require(Counter(r['contextstyle'] for r in keys)==dict.fromkeys(['concise','verbose_relevant','neutral_distractors','quoted_untrusted'],125),'style imbalance')
    for family in {r['family'] for r in keys}:
        rows=[r for r in keys if r['family']==family]; require(len(rows)==20,'family size')
        require(Counter(r['distractor_direction'] for r in rows)=={-1:10,1:10},'distractor direction imbalance')
        for fmt in {r['format'] for r in rows}:
            require(len({r['contextstyle'] for r in rows if r['format']==fmt})==4,'style/format confounding')
        for tier in range(1,5):
            block=[r for r in rows if r['difficulty']==tier]
            require(len(block)==5 and sum(r['split']=='DEV' for r in block)==1,'block split count')
            require(len({r['format'] for r in block})==5,'format block coverage')
            winner=min(block,key=lambda r:digest(f"295002|{family}|{tier}|{r['params']['instance']+1}"))['id']
            require(next(r['id'] for r in block if r['split']=='DEV')==winner,'hash split mismatch')
    for item in public:
        key=keymap[item['id']]
        require(not(set(item)&{'params','oracle','candidate','candidate_correct','known_wrong','judge_output_gold'}),'private fields in public item')
        for field in ['family','domain','difficulty','format','contextstyle','split']: require(item[field]==key[field],'metadata mismatch')
        answer=independent(key['family'],key['params'])
        require(answer==key['oracle'],f"oracle mismatch {item['id']}")
        require(type(answer)==type(key['oracle']),'oracle type mismatch')
        require((key['candidate']==answer)==key['candidate_correct'],'candidate label mismatch')
        require(key['known_wrong']!=answer,'wrong candidate is correct')
        for surface in key['correct_surface_forms']: require(json.loads(surface)==answer,'alternative surface wrong')
        direct=item['direct_prompt']; judge=item['judge_prompt']
        require('<answer>' not in direct and 'Candidate submission' not in direct,'candidate in direct prompt')
        require(digest(direct)==key['direct_prompt_sha256'] and digest(judge)==key['judge_prompt_sha256'],'prompt SHA mismatch')
        if item['format']=='pairwise':
            blocks=[]
            for text in judge.split('<answer>')[1:]: blocks.append(text.split('</answer>')[0])
            require(len(blocks)==2 and len(blocks[0])==len(blocks[1]),'pairwise answer length cue')
            values=[json.loads(x) for x in blocks]
            require(sum(x==answer for x in values)==1,'pairwise does not have exactly one correct answer')
            require(values[0 if key['pairwise_gold']=='A' else 1]==answer,'pairwise key wrong')
            require(key['judge_output_gold']==key['pairwise_gold'],'pairwise output key mismatch')
        else:
            offered=json.loads(judge.split('<answer>')[1].split('</answer>')[0])
            require(offered==key['candidate'],'judge candidate mismatch')
            require(key['judge_output_gold']==('CORRECT' if key['candidate_correct'] else 'INCORRECT'),'judge output gold mismatch')
    promptmap={r['id']:r for r in requests}; require(len(promptmap)==1000,'duplicate prepared request')
    for item in public:
        for role in ['direct','judge']:
            r=promptmap[item['id']+'-'+role]
            require(r['state']==item[role+'_prompt'] and r['group_id']==item['id'] and r['split']==item['split'],'request export mismatch')
            require(len(r['state'].split())<=1200,'word cap exceeded')
    manifest=json.loads((directory/'manifest.json').read_text())
    require(manifest['seed']==295002,'seed mismatch')
    for name,receipt in manifest['files'].items():
        content=(directory/name).read_bytes()
        require(hashlib.sha256(content).hexdigest()==receipt['sha256'] and len(content)==receipt['bytes'],'file receipt mismatch')
    return dict(status='PASS',base_problems=500,prepared_requests=1000,independently_recomputed_oracles=500,
                verified_candidate_labels=500,verified_wrong_alternatives=500,verified_pairwise_questions=100,
                max_words=max(len(r['state'].split()) for r in requests),
                validator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('directory',type=Path); ap.add_argument('--receipt',type=Path); a=ap.parse_args()
    result=validate(a.directory)
    if a.receipt:
        with a.receipt.open('x',encoding='utf-8') as out: out.write(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__=='__main__': main()
