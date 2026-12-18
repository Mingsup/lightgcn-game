"""Regenerate the research tables from archived JSON. No GPU or checkpoints needed."""
from common import HERE, FOLDS, SEEDS, np, json


def read(stem):
    return json.loads((HERE/(stem+'.json')).read_text(encoding='utf8'))


def byfold(stem):
    return {i:read(f'{stem}-{i}') for i in FOLDS}


def indexed(stem):
    out={}
    for f,rows in byfold(stem).items():
        for r in rows:
            key=f,r['seed']
            assert r['fold']==f and key not in out
            out[key]=r
    assert sorted(out)==keys
    return out


def avg(rows,field):
    return np.mean([r[field] for r in rows])


def same(a,b,names):
    for field in names:
        assert np.isclose(a[field],b[field],atol=1.e-11,rtol=0), (field,a,b)


def table(head,rows):
    def fmt(x):
        if isinstance(x,(float,np.floating)):
            assert np.isfinite(x)
            return f'{x:.7f}'
        return str(x)
    for row in [head,['---']*len(head),*rows]:
        assert len(row)==len(head)
        lines.append('| '+' | '.join(map(fmt,row))+' |')
    lines.append('')


keys=[(f,s) for f in FOLDS for s in SEEDS]
short=byfold('comparison')
long=byfold('comparison-long')
fit=byfold('fit')
ext=byfold('extension')
stress=indexed('stress')
local=indexed('local')
game=indexed('unilateral')
angles=indexed('angles')
edit={(f,r['seed'],r['label']):r['results'] for f,L in byfold('edit').items() for r in L}
beh={(r['fold'],r['seed']):r for r in read('behavior')}
ranking=['ndcg10','recall10']
fields=ranking+['hard_hhi','hhi','kl','tv']
for f in FOLDS:
    for tuning,report in [(fit[f],short[f]),(ext[f],long[f])]:
        for model in ['light','mf']:
            assert tuning[model]==report[model]
            choices=[r for r in tuning['grid'] if (r['k']==0)==(model=='mf')]
            best=max(choices,key=lambda r:np.mean(r['val_ndcg']))
            assert [best['k'],best['steps']]==report[model]
        for name,v in report['validation'].items():
            assert float(max(v,key=v.get))==report['chosen'][name]
        assert [r['seed'] for r in report['test']]==list(SEEDS)
    for e,r in zip(ext[f]['test'],long[f]['test'],strict=True):
        s=r['seed']
        assert s==e['seed']
        for name in ('light','mf'):
            same(e[name],r['metrics'][name],ranking+['top10_hhi','coverage'])
        for label,name in [('prior','prior3'),('tuned','light')]:
            init=edit[f,s,label]['initial']
            same(init,r['metrics'][name],ranking)
            assert abs(init['hard_hhi']-r['metrics'][name]['top10_hhi'])<1.e-12
        ss,ls,gs=stress[f,s],local[f,s],game[f,s]
        assert [ss['k'],ss['steps']]==[ls['k'],ls['steps']]==ext[f]['light']
        assert gs['movable']==ss['movable']==beh[f,s]['n_movable']
        for z in ('all10','all5','random10','subset10'):
            ev=edit[f,s,'tuned'][z]
            sv=ss['results'][z]
            lv=ls['results'][z]
            same(ev['full'],sv['full'],fields)
            same(sv['full'],lv['full'],fields)
            same(sv['freeze'],lv['freeze'],fields)
            if z=='all10':
                same(ev['remove_user'],sv['degree'],fields)
                same(ev['item_path'],sv['freeze'],fields)
            if z!='subset10':
                key={'all10':'strategic_10','all5':'strategic_5','random10':'random_10'}[z]
                same(edit[f,s,'prior'][z]['full'],beh[f,s]['scenarios'][key]['full'],ranking+['hhi','kl'])
        for name in ['full','local','freeze']:
            assert abs(ls['results']['all10'][name]['win_fraction']-gs[name]['above_base']/gs['movable'])<1.e-12

lines=['# MovieLens 100K 数值核对','','由 `summarize.py` 从本目录 JSON 生成。五组等权，每组三个种子等权。EASE 无随机性。不同组和种子间有重叠，所有差值均为描述统计。','',
       '## 静态推荐','','前两列步数以内部验证选择，后四列为扩展实验选中的 β。β 等于 0 时返回 LightGCN。','']
table(['组','测试用户','原层数/步数','扩展层数/步数','MF 步数','EASE λ','共曝光','热门度','残差','历史'],
      [[f,long[f]['n_eval'],'/'.join(map(str,short[f]['light'])),'/'.join(map(str,long[f]['light'])),
        long[f]['mf'][1],*[str(long[f]['chosen'][k]) for k in ['ease','audience','popularity','residual','history']]] for f in FOLDS])
rows=[]
for report,label in [(short,'初始'),(long,'扩展')]:
    for model in ('prior3','mf','light','audience','popularity','residual','history','ease'):
        items=[r['metrics'][model] for f in FOLDS for r in report[f]['test']]
        rows.append([label,model,*[avg(items,i) for i in ranking+['top10_hhi','coverage']]])
table(['网格','模型','NDCG@10','Recall@10','Top 10 HHI','物品覆盖率'],rows)

lines+=['## 二选一博弈','','每人在不动与指定的 10° 动作中选一个。单动指其余人均不动。保留指其余人都动时，行动优于自己单独撤回。胜过原状指全动后自己的曝光份额超过所有人都不动时。local 与 full 在单动时理论相同。','']
rows=[]
for method in ('full','local','freeze','direct'):
    for fold in [*FOLDS,'全部']:
        group=[x for (u,s),x in game.items() if fold in (u,'全部')]
        def count(field):
            return sum(x[method][field] for x in group)
        size=sum(x['movable'] for x in group)
        solo=count('solo_gain') if method in ('direct','freeze') else sum(x['solo_gain'] for x in group)
        rows.append([method,fold,size,solo,count('prefer_move'),count('above_base'),
                     count('lose_prefer_move'),np.mean([x[method]['above_base']/x['movable'] for x in group])])
table(['传播','组','实例','单动获益','保留','胜过原状','受损且保留','平均胜过原状比例'],rows)
checks=[c for r in game.values() for c in (r['solo_check'],r['full']['undo_check'],r['local']['undo_check'],
                                          r['freeze']['solo_check'],r['freeze']['undo_check'])]
uc=[c for r in local.values() for c in r['unilateral']]
lines += [f"GPU 单动及撤回与 CPU 完整重算抽查 {sum(c['checked'] for c in checks)} 次，最大相对误差 {max(c['max_relative_error'] for c in checks):.3g}。单动份额相对原状、撤回份额相对全动的最小相对差绝对值为 {min(c['min_relative_margin'] for c in checks):.4%}。以上核对覆盖 full、local 与 freeze。direct 用 CPU 直接公式。",'',
          f"单人有限改动样本 {len(uc)} 个，full 与 local 的自身份额差绝对值最大为 {max(abs(c['full']-c['local']) for c in uc):.3g}。初始梯度相对误差按 Frobenius 范数计算，冻结用户平均为 {np.mean([r['gradient_error']['freeze'] for r in local.values()]):.4%}，local 最大为 {max(r['gradient_error']['local'] for r in local.values()):.3g}。",'']
lines+=['### 允许更多角度时的单人偏离','','其他创作者仍然选择 10°。下表每行只换一个人的动作，沿同一条球面曲线改变角度。分母为全动时该人的曝光。','']
rows=[]
for name in ('full','local'):
    for angle in ('5','15'):
        trials=[r[name][angle] for r in angles.values()]
        rows.append([name,angle,sum(r['prefer_switch'] for r in trials),sum(r['prefer_stay'] for r in trials),
                     min(r['check']['min_relative_margin'] for r in trials),avg(trials,'median_gain')])
table(['传播','偏离至','严格获益','严格受损','最小相对差绝对值','各次中位相对变化的均值'],rows)
lines+=['## 同步调整后的排序及曝光','','Top 10 HHI 用有正例的测试用户的前十位频次计算。软 HHI、KL、TV 用全用户平均 softmax 曝光计算。KL 和 TV 的参照为同一调整下的 direct，初始行参照自身。方法定义见 [研究记录](README.md)。','']
def metrics(rows):
    return [avg(rows,i) for i in fields]
head=['场景','方法','NDCG@10','Recall@10','Top 10 HHI','软 HHI','KL','TV']
rows=[['原状','light',*metrics([edit[f,s,'tuned']['initial'] for f,s in keys])]]
scenarios={'all10':'全员 10°','all5':'全员 5°','subset10':'抽 10% 动 10°',
           'random10':'随机 10°','common10':'朝平均用户 10°'}
for z,desc in scenarios.items():
    for method in ('full','local','masked','freeze'):
        items=[r['results'][z][method] for r in local.values()]
        rows.append([desc,method,*metrics(items)])
    if z!='common10':
        rows.append([desc,'direct',*metrics([edit[f,s,'tuned'][z]['direct'] for f,s in keys])])
table(head,rows)
lines+=['### 全员 10° 按组比较','']
rows=[]
for f in FOLDS:
    for name in ('full','local','masked','freeze','direct'):
        items=[edit[f,s,'tuned']['all10'][name] if name=='direct' else local[f,s]['results']['all10'][name] for s in SEEDS]
        rows.append([f,name,*metrics(items)])
table(['组']+head[1:],rows)
lines+=['### 补充对照','','以下保持同一份原始动作。adaptive10 另按 degree 的规则重算初始动作，表中只列 degree 自身的结果。','']
rows=[]
for name in ('user_path','item_path','remove_user','remove_item','project','uniform','matched','energy'):
    rows.append(['全员 10°',name,*metrics([edit[f,s,'tuned']['all10'][name] for f,s in keys])])
for name in ('degree','centered','scaled','uniform'):
    rows.append(['只校正用户',name,*metrics([r['results']['all10'][name] for r in stress.values()])])
rows.append(['adaptive10','degree',*metrics([r['results']['adaptive10']['degree'] for r in stress.values()])])
table(head,rows)
rows=[]
for z,desc in scenarios.items():
    rows.append([desc,*[avg([r['results'][z] for r in stress.values()],key) for key in ['input_share','removed_user_share']],
                 avg([r['results'][z] for r in local.values()],'retained')])
table(['场景','输入在度方向上的能量比例','degree 去除的用户增量能量比例','local 保留的用户增量能量比例'],rows)
lines+=['## 预先固定的三层 70 步实验','','初始值及硬排序数据见上文的 prior3 和原始 edit 文件。该表只展示全用户软曝光。','']
rows=[]
for z in ('strategic_5','strategic_10','random_5','random_10'):
    for name in ('full','direct','balanced'):
        items=[r['scenarios'][z][name] for r in beh.values()]
        rows.append([z,name,*[avg(items,i) for i in ranking+['hhi','kl']]])
table(['场景','方法','NDCG@10','Recall@10','软 HHI','KL'],rows)
lines+=[f"三方向有限差分共 {sum(r['gradient_check']['directions'] for r in beh.values())} 次，最大绝对误差 {max(r['gradient_check']['max_abs_error'] for r in beh.values()):.3g}。",'']
(HERE/'tables.md').write_text('\n'.join(lines),encoding='utf8')
print('Validated',len(keys),'paired cases. Wrote tables.md.')

