from protocol import *
import platform,importlib.metadata
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def verify():
 a=pd.read_csv('selection.csv')
 d=pd.read_pickle('selected.pkl')
 assert a.block.nunique()==len(a)==29 and a.quad.nunique()==12
 assert len(d)==190248 and d.notna().all().all()
 assert not set(d.columns)&{'PEF','DRHO','DTS'}
 assert sha(src)==json.loads(Path('inventory.json').read_text())['sha256']
 donor_checks=0
 for k,r in a.iterrows():
  h=d[d.id==k]
  assert len(h)==r.continuous and segments(h).nunique()==1
  s=json.loads(Path(f'audit/{k}.json').read_text())
  for i in range(29):
   assert set(s['donors'][str(i)])==set(range(29))-{k,i}
   donor_checks+=1
  for key,col in [('f','FORMATION'),('g','GROUP')]:
   assert set(s['vocab'][key])==set(d[d.id!=k][col].unique())
 files=list(Path('api').glob('*.py'))+list(Path('.').glob('*.py'))+list(Path('.').glob('*.sh'))+[Path(p) for p in ('inventory.csv','selection.csv','links.csv.gz','prompts.json.gz','selected.pkl','../../configs/recon/fac_gan_base.py','../../src/models/north_sea_models.py')]
 packages=['numpy','scipy','pandas','torch','scikit-learn','lightgbm','xgboost-cpu','transformers','accelerate','bitsandbytes','tokenizers']
 info=dict(source=str(src),source_hash=sha(src),split='29 independent well identifiers; one longest continuous interval per well-number block, 2048 minimum samples, alphabetical tie break. No cross-basin inference.',rows=len(d),donor_checks=donor_checks,seeds=seeds,python=platform.python_version(),versions={p:importlib.metadata.version(p) for p in packages},sha256={str(p):sha(p) for p in files},m50='[floor(0.3*N), floor(0.3*N)+floor(N/2))',m100='all rows',ci='10000 percentile bootstrap replicates; wells resampled after averaging seeds, not depth samples. Paired differences are model minus subtract.',scope='Metadata-matched trees use no observed targets at inference; neural models receive allowed observed shoulders in M50. Cross-model comparison primary M100.',sp='Per selected interval median of observed SP; no lithology filtering.',models='Domain is deterministic rule-conditioned, LLM is official deepseek-flash with OOF offsets. Neither represents the archived DeepSeek model.',limitations=['Well blocks are administrative identifiers, not minimum Euclidean distances.','The six-class clean mapping drops unmapped code 93000.','Top shifts and missing metadata in Domain change both formation and group. Wrong cyclic relabeling is a stress test, not an observed error rate.','DeepSeek cost is computed from returned usage. Historical provider cost and individual round-trip latency unavailable from usage logs.'])
 Path('manifest.json').write_text(json.dumps(info,indent=2))
 print(donor_checks)
if __name__=='__main__':verify()
