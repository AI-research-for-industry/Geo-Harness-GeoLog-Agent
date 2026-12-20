from prepare import *
import requests,subprocess,time,datetime as dt,sys,threading,sqlite3,concurrent.futures as cf,os,math,fcntl
DS='https://api.deepseek.com/chat/completions'
db=sqlite3.connect(D/'calls.sqlite',check_same_thread=False,timeout=60)
db.execute('CREATE TABLE IF NOT EXISTS calls(id INTEGER PRIMARY KEY,provider,run,key,mode,attempt,started,elapsed,status,model,request_json,response_json,reserve REAL,cost REAL,upper REAL,ok INTEGER,result_json)')
db.commit()
lock=threading.Lock()
def secret(name):
 return subprocess.check_output([Path.home()/'.ai-shared/skills/share-docs/scripts/get-credential.sh',name],text=True).strip()
def utc():return dt.datetime.now(dt.timezone.utc)
def price(created,usage):
 b=dt.datetime.fromtimestamp(created,dt.timezone(dt.timedelta(hours=8)))
 assert b.year==2026 and b.month==12 and b.day>=17
 hit=usage['prompt_cache_hit_tokens'];miss=usage['prompt_cache_miss_tokens'];out=usage['completion_tokens']
 assert hit+miss==usage['prompt_tokens']
 peak=b.weekday()<5 and (9<=b.hour<12 or 14<=b.hour<18)
 upper=(hit*.04+miss*2+out*8)/1e6
 return upper if peak else upper/2,upper
def parse(text,t):
 p=json.loads(text)['p']
 assert isinstance(p,list) and len(p)==t['n']
 if t['mode']=='direct':
  assert all(isinstance(a,list) and len(a)==2 and all(type(v) in (float,int) and math.isfinite(v) for v in a) for a in p)
 else:assert all(type(a) is int and 0<=a<=5 for a in p)
 return p
def do(item):
 run,key,t=item
 with lock:
  prev=db.execute('select ok from calls where run=? and key=? and provider=?',(run,key,'ds')).fetchall()
  if any(r[0] for r in prev):return
  attempt=len(prev)
 if attempt>=3:return
 payload=dict(model='deepseek-flash',temperature=0,thinking={'type':'disabled'},response_format={'type':'json_object'},messages=t['messages'],max_tokens=640 if t['mode']=='direct' else 192)
 data=json.dumps(payload,ensure_ascii=False)
 # Pessimistic UTF-8 byte count, overhead and all requested output tokens at peak. Unknown outcomes retain full reserve.
 reserve=((len(data.encode())+1024)*2+payload['max_tokens']*8)/1e6
 with lock,db:
  used=db.execute('select coalesce(sum(coalesce(upper,reserve)),0) from calls').fetchone()[0]
  if used+reserve>38:raise RuntimeError('DS budget ceiling')
  row=db.execute('insert into calls(provider,run,key,mode,attempt,started,request_json,reserve) values(?,?,?,?,?,?,?,?)',('ds',run,key,t['mode'],attempt,utc().isoformat(),data,reserve)).lastrowid
 started=time.monotonic();response={};status=0;result=None;cost=upper=None;halt=False
 try:
  r=requests.post(DS,headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'},data=data.encode(),timeout=(10,100),allow_redirects=False)
  status=r.status_code
  if status==200:
   response=r.json();assert response['model']=='deepseek-flash'
   cost,upper=price(response['created'],response['usage'])
   assert upper<=reserve
   choice=response['choices'][0]
   assert choice['finish_reason']=='stop'
   result=parse(choice['message']['content'],t)
  else:
   response={'error_type':r.json().get('error',{}).get('type'),'http':status}
   halt=status in [400,401,402,403,404]
 except Exception as e:
  response['parse_or_transport_error']=type(e).__name__
  if status==200 and upper is None:halt=True
 elapsed=time.monotonic()-started
 with lock,db:
  db.execute('update calls set elapsed=?,status=?,model=?,response_json=?,cost=?,upper=?,ok=?,result_json=? where id=?',(elapsed,status,response.get('model'),json.dumps(response,ensure_ascii=False),cost,upper,int(result is not None),json.dumps(result),row))
  if row%100==0 or row<=2:print(row,t['mode'],status,elapsed,cost, bool(result),flush=True)
 if halt:raise RuntimeError(f'API contract failure {row} {status}')
def jobs():
 with gzip.open(D/'requests.json.gz','rt') as f:tasks=json.load(f)
 return [(run,k,v) for run,mode in [('main','full'),('main','direct'),('repeat1','full'),('main','logs'),('main','named'),('main','offset'),('repeat2','full'),('main','inner')]+[(r,m) for r in ['repeat1','repeat2'] for m in ['logs','named','offset']] for k,v in tasks.items() if v['mode']==mode]
if __name__=='__main__':
 guard=open(D/'ds.lock','a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
 token=secret('DEEPSEEK_API_KEY');j=jobs()
 if sys.argv[1]=='probe':
  do(j[0]);do(next(v for v in j if v[-1]['mode']=='direct'))
 else:
  for cycle in range(3):
   with cf.ThreadPoolExecutor(max_workers=20) as pool:
    for i in range(0,len(j),60):
     list(pool.map(do,j[i:i+60]))
     if db.execute('select count(*) from calls where ok=0 and id>(select max(id)-60 from calls)').fetchone()[0]>15:raise RuntimeError('too many failures')
   n=db.execute('select count(*) from calls where ok=1').fetchone()[0]
   print('complete',n,len(j),flush=True)
   if n==len(j):break
   time.sleep(4)
  assert n==len(j)
